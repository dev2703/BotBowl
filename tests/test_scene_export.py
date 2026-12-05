"""
Checks for the headset scene export's pure-numpy half: triangulation, primitive meshes,
part merging, the ``/scene.bin`` layout and body poses. Runs on a laptop with numpy only:

    uv run --with pytest pytest tests/test_scene_export.py
"""

from __future__ import annotations

import gzip
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "teleop"))

from quest_math import quat_to_mat, rot_z  # noqa: E402
from scene_export import (  # noqa: E402
    Part,
    box_mesh,
    capsule_mesh,
    cylinder_mesh,
    merge_parts,
    pack_scene,
    rigid_pose,
    triangulate,
    unpack_scene,
)

AXES = {"X": 0, "Y": 1, "Z": 2}
SEGMENTS = 24  # the builders' default; divisible by 4, so the rim touches +-radius on both cross axes


def fans(counts, indices) -> dict[int, list[tuple[int, ...]]]:
    """Triangles grouped by the face they came from, in the order they were emitted."""
    triangles, faces = triangulate(np.array(counts), np.array(indices))
    assert triangles.shape == (len(faces), 3)
    grouped: dict[int, list[tuple[int, ...]]] = {}
    for triangle, face in zip(triangles.tolist(), faces.tolist()):
        grouped.setdefault(face, []).append(tuple(triangle))
    return grouped


def signed_volume(points: np.ndarray, triangles: np.ndarray) -> float:
    """Volume enclosed by a closed mesh; positive when the triangles wind counter-clockwise seen from outside."""
    a, b, c = (points[triangles[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def welded(points: np.ndarray, triangles: np.ndarray, tolerance: float = 1e-9) -> np.ndarray:
    """
    Triangles re-indexed so coincident points share one index, without the zero-area ones.

    The lathe builders repeat a pole as a ring of identical points, so the surface only
    closes once those are treated as a single vertex.
    """
    keys = np.round(np.asarray(points) / tolerance).astype(np.int64)
    _, index = np.unique(keys, axis=0, return_inverse=True)
    t = index.reshape(-1)[triangles]
    return t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]


def assert_valid_indices(points: np.ndarray, triangles: np.ndarray) -> None:
    assert points.ndim == 2 and points.shape[1] == 3
    assert triangles.ndim == 2 and triangles.shape[1] == 3
    assert np.issubdtype(triangles.dtype, np.integer)
    assert triangles.min() >= 0
    assert triangles.max() < len(points)
    assert np.isfinite(points).all()


def assert_closed(points: np.ndarray, triangles: np.ndarray) -> None:
    """Every edge is used by exactly two triangles, which traverse it in opposite directions."""
    t = welded(points, triangles)
    assert len(t) > 0
    directed = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    unique, counts = np.unique(directed, axis=0, return_counts=True)
    assert (counts == 1).all()  # no edge walked twice the same way: consistent winding
    forward = {tuple(edge) for edge in unique.tolist()}
    assert all((b, a) in forward for a, b in forward)  # and each has its opposite: no holes


def assert_extents(points: np.ndarray, expected: tuple[float, float, float]) -> None:
    half = np.array(expected) / 2
    assert np.allclose(points.max(axis=0), half, atol=1e-9)
    assert np.allclose(points.min(axis=0), -half, atol=1e-9)


def ngon_area(radius: float, segments: int = SEGMENTS) -> float:
    """Area of the regular polygon the builders use in place of a circle."""
    return segments / 2 * radius * radius * math.sin(2 * math.pi / segments)


def corner_coordinates(part: Part) -> np.ndarray:
    """The three corner positions of every triangle, shape (T, 3, 3)."""
    return np.asarray(part.positions)[np.asarray(part.indices).reshape(-1)].reshape(-1, 3, 3)


def shifted_box(half, offset, body: int, color) -> Part:
    points, triangles = box_mesh(half)
    return Part(body, color, points + np.array(offset, dtype=float), triangles.reshape(-1))


def row_matrix(rotation: np.ndarray, translation, scale=(1.0, 1.0, 1.0)) -> np.ndarray:
    """USD-style 4x4 that scales, then rotates, then translates a row vector: ``[p, 1] @ M``."""
    matrix = np.eye(4)
    matrix[:3, :3] = np.diag(scale) @ rotation.T
    matrix[3, :3] = translation
    return matrix


def random_quat(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


# ---------------------------------------------------------------------- triangulate


def test_triangles_pass_through():
    triangles, faces = triangulate(np.array([3, 3]), np.array([0, 1, 2, 2, 1, 3]))
    assert triangles.tolist() == [[0, 1, 2], [2, 1, 3]]
    assert faces.tolist() == [0, 1]


def test_quad_becomes_a_two_triangle_fan():
    triangles, faces = triangulate(np.array([4]), np.array([10, 11, 12, 13]))
    assert triangles.tolist() == [[10, 11, 12], [10, 12, 13]]
    assert faces.tolist() == [0, 0]


def test_pentagon_becomes_a_three_triangle_fan():
    triangles, faces = triangulate(np.array([5]), np.array([4, 3, 2, 1, 0]))
    assert triangles.tolist() == [[4, 3, 2], [4, 2, 1], [4, 1, 0]]
    assert faces.tolist() == [0, 0, 0]


def test_mixed_face_sizes_keep_their_face_index():
    # A quad, a triangle, a pentagon, then another triangle.
    counts = [4, 3, 5, 3]
    indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    assert fans(counts, indices) == {
        0: [(0, 1, 2), (0, 2, 3)],
        1: [(4, 5, 6)],
        2: [(7, 8, 9), (7, 9, 10), (7, 10, 11)],
        3: [(12, 13, 14)],
    }
    triangles, faces = triangulate(np.array(counts), np.array(indices))
    assert len(triangles) == len(faces) == sum(n - 2 for n in counts)


def test_triangulate_accepts_lists_and_small_integer_types():
    from_lists = triangulate([4, 3], [0, 1, 2, 3, 3, 2, 4])
    from_int32 = triangulate(np.array([4, 3], dtype=np.int32), np.array([0, 1, 2, 3, 3, 2, 4], dtype=np.int32))
    for triangles, faces in (from_lists, from_int32):
        assert np.issubdtype(triangles.dtype, np.integer) and np.issubdtype(faces.dtype, np.integer)
        assert sorted(triangles.tolist()) == [[0, 1, 2], [0, 2, 3], [3, 2, 4]]
        assert sorted(faces.tolist()) == [0, 0, 1]


def test_triangulate_empty_input():
    triangles, faces = triangulate(np.array([], dtype=np.int32), np.array([], dtype=np.int32))
    assert triangles.shape == (0, 3)
    assert faces.shape == (0,)


@pytest.mark.parametrize(
    ("counts", "indices"),
    [
        ([4], [0, 1, 2]),  # a face claims more vertices than there are indices
        ([3], [0, 1, 2, 3]),  # indices left over
        ([3, 4], [0, 1, 2, 3, 4, 5]),
        ([], [0, 1, 2]),  # indices but no faces
        ([3], []),  # faces but no indices
    ],
)
def test_triangulate_inconsistent_counts_return_empty(counts, indices):
    triangles, faces = triangulate(np.array(counts, dtype=np.int64), np.array(indices, dtype=np.int64))
    assert triangles.shape == (0, 3)
    assert faces.shape == (0,)


def test_faces_with_fewer_than_three_vertices_give_no_triangles():
    triangles, faces = triangulate(np.array([2, 1]), np.array([0, 1, 2]))
    assert triangles.shape == (0, 3)
    assert faces.shape == (0,)
    # Next to a real face they are skipped, and the real face keeps its own index.
    assert fans([2, 4, 0, 3], [0, 1, 2, 3, 4, 5, 6, 7, 8]) == {1: [(2, 3, 4), (2, 4, 5)], 3: [(6, 7, 8)]}


def test_winding_order_is_preserved():
    # Polygons in the z = 0 plane: counter-clockwise seen from +Z gives +Z normals, reversed gives -Z.
    for sides in (3, 4, 5, 8):
        angles = np.linspace(0.0, 2 * np.pi, sides, endpoint=False)
        points = np.stack([np.cos(angles), np.sin(angles), np.zeros(sides)], axis=1)
        for order, expected in ((np.arange(sides), 1.0), (np.arange(sides)[::-1], -1.0)):
            triangles, _ = triangulate(np.array([sides]), order)
            a, b, c = (points[triangles[:, k]] for k in range(3))
            normals = np.cross(b - a, c - a)
            assert len(triangles) == sides - 2
            assert (np.sign(normals[:, 2]) == expected).all()
            # The fan covers the polygon exactly once.
            assert abs(normals[:, 2]).sum() / 2 == pytest.approx(sides / 2 * math.sin(2 * math.pi / sides))


# ---------------------------------------------------------------------- box


def test_box_shape_and_extents():
    points, triangles = box_mesh((0.1, 0.2, 0.35))
    assert points.shape == (8, 3)
    assert triangles.shape == (12, 3)
    assert_valid_indices(points, triangles)
    assert sorted(np.unique(triangles).tolist()) == list(range(8))
    assert_extents(points, (0.2, 0.4, 0.7))
    assert np.allclose(np.abs(points), [0.1, 0.2, 0.35])  # every point is a corner


def test_box_is_closed_and_faces_outward():
    half = (0.1, 0.2, 0.35)
    points, triangles = box_mesh(half)
    assert_closed(points, triangles)
    assert signed_volume(points, triangles) == pytest.approx(8 * half[0] * half[1] * half[2])
    # Each triangle lies in one face of the box and its normal points away from the centre.
    a, b, c = (points[triangles[:, k]] for k in range(3))
    normals = np.cross(b - a, c - a)
    assert (np.count_nonzero(np.abs(normals) > 1e-12, axis=1) == 1).all()
    assert (np.einsum("ij,ij->i", normals, a + b + c) > 0).all()


# ---------------------------------------------------------------------- capsule


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_capsule_extents_follow_the_axis(axis):
    radius, height = 0.05, 0.3
    points, triangles = capsule_mesh(radius, height, axis)
    assert_valid_indices(points, triangles)
    expected = [2 * radius] * 3
    expected[AXES[axis]] = height + 2 * radius
    assert_extents(points, tuple(expected))


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_capsule_points_lie_on_the_capsule_surface(axis):
    radius, height = 0.05, 0.3
    points, _ = capsule_mesh(radius, height, axis)
    # Distance to the axis segment between the two hemisphere centres is the radius everywhere.
    nearest = np.zeros_like(points)
    nearest[:, AXES[axis]] = np.clip(points[:, AXES[axis]], -height / 2, height / 2)
    assert np.allclose(np.linalg.norm(points - nearest, axis=1), radius, atol=1e-12)


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_capsule_is_closed_and_faces_outward(axis):
    radius, height = 0.05, 0.3
    points, triangles = capsule_mesh(radius, height, axis)
    assert_closed(points, triangles)
    analytic = math.pi * radius**2 * height + 4 / 3 * math.pi * radius**3
    volume = signed_volume(points, triangles)
    # Inscribed in the true capsule, so a little smaller: 24 segments and 8 rings lose under 3 %.
    assert 0.97 * analytic < volume < analytic


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_sphere_points_are_all_at_the_radius(axis):
    radius = 0.11
    points, triangles = capsule_mesh(radius, 0.0, axis)
    assert_valid_indices(points, triangles)
    assert np.allclose(np.linalg.norm(points, axis=1), radius, atol=1e-12)
    assert_extents(points, (2 * radius,) * 3)


def test_sphere_is_closed_and_faces_outward():
    radius = 0.11
    points, triangles = capsule_mesh(radius, 0.0)
    assert_closed(points, triangles)
    analytic = 4 / 3 * math.pi * radius**3
    volume = signed_volume(points, triangles)
    assert 0.97 * analytic < volume < analytic
    # Away from the collapsed pole and equator bands, each triangle's normal points along its centroid.
    a, b, c = (points[triangles[:, k]] for k in range(3))
    normals = np.cross(b - a, c - a)
    solid = np.linalg.norm(normals, axis=1) > 1e-12
    assert solid.sum() == len(welded(points, triangles))
    assert (np.einsum("ij,ij->i", normals[solid], (a + b + c)[solid]) > 0).all()


def test_capsule_volume_converges_with_tessellation():
    radius, height = 0.05, 0.3
    analytic = math.pi * radius**2 * height + 4 / 3 * math.pi * radius**3
    coarse = signed_volume(*capsule_mesh(radius, height, segments=12, rings=4))
    fine = signed_volume(*capsule_mesh(radius, height, segments=96, rings=32))
    assert coarse < fine < analytic
    assert fine == pytest.approx(analytic, rel=2e-3)


def test_capsule_tessellation_parameters_set_the_mesh_size():
    for segments, rings in ((24, 8), (12, 4), (7, 3)):
        points, triangles = capsule_mesh(0.05, 0.3, segments=segments, rings=rings)
        assert points.shape == (2 * (rings + 1) * segments, 3)
        assert_valid_indices(points, triangles)
        assert_closed(points, triangles)
        # Two caps of `segments` triangles, and two per segment for every other band.
        assert len(welded(points, triangles)) == 2 * segments + 2 * segments * (2 * rings - 1)


# ---------------------------------------------------------------------- cylinder and cone


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_cylinder_extents_follow_the_axis(axis):
    radius, height = 0.04, 0.25
    points, triangles = cylinder_mesh(radius, height, axis)
    assert_valid_indices(points, triangles)
    expected = [2 * radius] * 3
    expected[AXES[axis]] = height
    assert_extents(points, tuple(expected))
    # Every point is on one of the two end planes, on the axis or on the rim.
    along = points[:, AXES[axis]]
    across = np.linalg.norm(np.delete(points, AXES[axis], axis=1), axis=1)
    assert np.allclose(np.abs(along), height / 2)
    assert (np.isclose(across, 0.0) | np.isclose(across, radius)).all()


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_cylinder_is_closed_and_faces_outward(axis):
    radius, height = 0.04, 0.25
    points, triangles = cylinder_mesh(radius, height, axis)
    assert_closed(points, triangles)
    volume = signed_volume(points, triangles)
    analytic = math.pi * radius**2 * height
    assert 0.98 * analytic < volume < analytic  # a 24-gon covers 98.9 % of its circle
    assert volume == pytest.approx(ngon_area(radius) * height)  # and the prism itself is exact
    assert len(welded(points, triangles)) == 4 * SEGMENTS  # two caps and two triangles per side


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_cone_has_its_tip_at_the_positive_end(axis):
    radius, height = 0.04, 0.25
    points, triangles = cylinder_mesh(radius, height, axis, top_radius=0.0)
    assert_valid_indices(points, triangles)
    expected = [2 * radius] * 3
    expected[AXES[axis]] = height
    assert_extents(points, tuple(expected))
    along = points[:, AXES[axis]]
    across = np.linalg.norm(np.delete(points, AXES[axis], axis=1), axis=1)
    assert np.allclose(across[along > 0], 0.0)  # the top has collapsed onto the axis
    assert np.isclose(across[along < 0].max(), radius)  # the base keeps its radius


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_cone_is_closed_and_faces_outward(axis):
    radius, height = 0.04, 0.25
    points, triangles = cylinder_mesh(radius, height, axis, top_radius=0.0)
    assert_closed(points, triangles)
    volume = signed_volume(points, triangles)
    analytic = math.pi * radius**2 * height / 3
    assert 0.98 * analytic < volume < analytic
    assert volume == pytest.approx(ngon_area(radius) * height / 3)
    assert len(welded(points, triangles)) == 2 * SEGMENTS  # the base cap and one triangle per side


def test_truncated_cone_volume():
    bottom, top, height = 0.04, 0.015, 0.25
    points, triangles = cylinder_mesh(bottom, height, top_radius=top)
    assert_valid_indices(points, triangles)
    assert_closed(points, triangles)
    assert np.isclose(np.linalg.norm(points[points[:, 2] > 0, :2], axis=1).max(), top)
    assert np.isclose(np.linalg.norm(points[points[:, 2] < 0, :2], axis=1).max(), bottom)
    analytic = math.pi * height / 3 * (bottom**2 + bottom * top + top**2)
    volume = signed_volume(points, triangles)
    assert 0.98 * analytic < volume < analytic
    assert volume == pytest.approx(analytic * ngon_area(1.0) / math.pi)


def test_cylinder_volume_converges_with_tessellation():
    radius, height = 0.04, 0.25
    analytic = math.pi * radius**2 * height
    coarse = signed_volume(*cylinder_mesh(radius, height, segments=8))
    fine = signed_volume(*cylinder_mesh(radius, height, segments=256))
    assert coarse < fine < analytic
    assert fine == pytest.approx(analytic, rel=2e-4)


def test_axis_defaults_to_z_and_other_axes_are_rotations_of_it():
    for build in (lambda **kw: capsule_mesh(0.05, 0.3, **kw), lambda **kw: cylinder_mesh(0.04, 0.25, **kw)):
        default_points, default_triangles = build()
        z_points, z_triangles = build(axis="Z")
        assert np.array_equal(default_points, z_points)
        assert np.array_equal(default_triangles, z_triangles)
        for axis in ("X", "Y"):
            points, triangles = build(axis=axis)
            assert np.array_equal(triangles, z_triangles)
            # A proper rotation (no mirroring) takes the Z mesh onto this one, with +Z going to +axis.
            solution, *_ = np.linalg.lstsq(z_points, points, rcond=None)
            rotation = solution.T
            assert np.allclose(z_points @ rotation.T, points, atol=1e-12)
            assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)
            assert np.linalg.det(rotation) == pytest.approx(1.0)
            assert np.allclose(rotation @ [0.0, 0.0, 1.0], np.eye(3)[AXES[axis]], atol=1e-9)


# ---------------------------------------------------------------------- merge_parts


def test_parts_with_same_body_and_colour_merge():
    red = (0.8, 0.1, 0.1)
    first = shifted_box((0.1, 0.1, 0.1), (0.0, 0.0, 0.0), 0, red)
    second = shifted_box((0.05, 0.2, 0.3), (1.0, 2.0, 3.0), 0, red)
    sphere_points, sphere_triangles = capsule_mesh(0.07, 0.0)
    third = Part(0, red, sphere_points - 5.0, sphere_triangles.reshape(-1))
    before = np.concatenate([corner_coordinates(p) for p in (first, second, third)])

    merged = merge_parts([first, second, third])

    assert len(merged) == 1
    part = merged[0]
    assert part.body == 0
    assert tuple(part.color) == pytest.approx(red)
    assert part.positions.shape == (8 + 8 + len(sphere_points), 3)
    assert part.indices.shape == (3 * (12 + 12 + len(sphere_triangles)),)
    assert part.indices.max() < len(part.positions)
    # Each merged triangle still points at the coordinates it had in its own part.
    assert np.allclose(corner_coordinates(part), before, atol=1e-6)
    # The second and third parts' indices were shifted past the vertices that precede them.
    assert part.indices[:36].max() == 7
    assert part.indices[36:72].min() == 8 and part.indices[36:72].max() == 15
    assert part.indices[72:].min() == 16


def test_merged_parts_are_float32_and_uint32():
    parts = [
        shifted_box((0.1, 0.1, 0.1), (0, 0, 0), 0, (0.8, 0.1, 0.1)),  # float64 positions, int64 indices
        shifted_box((0.1, 0.1, 0.1), (1, 0, 0), 0, (0.8, 0.1, 0.1)),
        shifted_box((0.1, 0.1, 0.1), (2, 0, 0), 3, (0.2, 0.2, 0.9)),  # a part with nothing to merge with
    ]
    assert parts[0].positions.dtype == np.float64 and parts[0].indices.dtype == np.int64
    merged = merge_parts(parts)
    assert len(merged) == 2
    for part in merged:
        assert part.positions.dtype == np.float32
        assert part.indices.dtype == np.uint32
        assert part.positions.ndim == 2 and part.positions.shape[1] == 3
        assert part.indices.ndim == 1 and part.indices.size % 3 == 0


def test_different_bodies_or_colours_stay_separate():
    red, blue = (0.8, 0.1, 0.1), (0.1, 0.1, 0.8)
    parts = [
        shifted_box((0.1, 0.1, 0.1), (0, 0, 0), 1, red),
        shifted_box((0.1, 0.1, 0.1), (1, 0, 0), 0, red),
        shifted_box((0.1, 0.1, 0.1), (2, 0, 0), 0, blue),
        shifted_box((0.1, 0.1, 0.1), (3, 0, 0), -1, red),
        shifted_box((0.1, 0.1, 0.1), (4, 0, 0), 0, red),
        shifted_box((0.1, 0.1, 0.1), (5, 0, 0), 1, blue),
    ]

    merged = merge_parts(parts)

    keys = [(part.body, tuple(round(c, 3) for c in part.color)) for part in merged]
    assert keys == [(-1, red), (0, blue), (0, red), (1, blue), (1, red)]  # ordered by body, then colour
    by_key = dict(zip(keys, merged))
    # Only the two red boxes on body 0 were joined, in the order they were given.
    assert [len(part.positions) for part in merged] == [8, 8, 16, 8, 8]
    expected = np.concatenate([corner_coordinates(parts[1]), corner_coordinates(parts[4])])
    assert np.allclose(corner_coordinates(by_key[(0, red)]), expected, atol=1e-6)
    # The others carry their own geometry unchanged.
    for source in (parts[0], parts[2], parts[3], parts[5]):
        target = by_key[(source.body, source.color)]
        assert np.allclose(corner_coordinates(target), corner_coordinates(source), atol=1e-6)
    # No triangle was lost or invented.
    assert sum(part.indices.size for part in merged) == sum(part.indices.size for part in parts)


def test_colours_that_differ_only_by_float_noise_merge():
    as_float32 = tuple(np.float32(c) for c in (0.62, 0.64, 0.67))  # how a colour read from USD arrives
    parts = [
        shifted_box((0.1, 0.1, 0.1), (0, 0, 0), 2, (0.62, 0.64, 0.67)),
        shifted_box((0.1, 0.1, 0.1), (1, 0, 0), 2, as_float32),
    ]
    merged = merge_parts(parts)
    assert len(merged) == 1
    assert tuple(merged[0].color) == pytest.approx((0.62, 0.64, 0.67), abs=1e-3)
    assert all(isinstance(c, float) for c in merged[0].color)


def test_merge_leaves_its_inputs_alone():
    parts = [shifted_box((0.1, 0.1, 0.1), (k, 0, 0), 0, (0.5, 0.5, 0.5)) for k in range(3)]
    positions = [part.positions.copy() for part in parts]
    indices = [part.indices.copy() for part in parts]
    merge_parts(parts)
    for part, p, i in zip(parts, positions, indices):
        assert np.array_equal(part.positions, p)
        assert np.array_equal(part.indices, i)
    assert merge_parts([]) == []


# ---------------------------------------------------------------------- pack_scene / unpack_scene


def example_scene() -> tuple[list[str], list[Part], dict, int]:
    bodies = ["/World/envs/env_0/Robot/base_link", "/World/envs/env_0/Robot/link_1", "/World/envs/env_0/Ball"]
    sphere_points, sphere_triangles = capsule_mesh(0.11, 0.0)
    cone_points, cone_triangles = cylinder_mesh(0.03, 0.2, "X", top_radius=0.0)
    parts = merge_parts(
        [
            shifted_box((2.0, 0.5, 0.01), (1.0, 0.0, -0.01), -1, (0.55, 0.35, 0.2)),  # static lane
            shifted_box((0.1, 0.1, 0.05), (0.0, 0.0, 0.05), 0, (0.1, 0.1, 0.1)),
            shifted_box((0.02, 0.02, 0.1), (0.0, 0.0, 0.2), 0, (0.1, 0.1, 0.1)),
            Part(1, (0.9, 0.9, 0.95), cone_points, cone_triangles.reshape(-1)),
            Part(2, (0.123456, 0.5, 1.0), sphere_points, sphere_triangles.reshape(-1)),
        ]
    )
    view = {"eye": [-0.6, 0.0, 1.5], "target": [1.0, 0.0, 0.3], "label": "lane 1", "nested": {"fov": 70}}
    return bodies, parts, view, 1733400000


def split_payload(data: bytes) -> tuple[dict, int]:
    """The header and the offset of the blob, read the way the headset page reads them."""
    (header_bytes,) = struct.unpack_from("<I", data, 4)
    return json.loads(data[8 : 8 + header_bytes].decode()), 8 + header_bytes


def test_scene_round_trip():
    bodies, parts, view, scene_id = example_scene()

    header, unpacked = unpack_scene(pack_scene(bodies, parts, view, scene_id))

    assert header["bodies"] == bodies
    assert header["view"] == view
    assert header["id"] == scene_id
    assert len(header["parts"]) == len(unpacked) == len(parts) == 4
    for original, result in zip(parts, unpacked):
        assert result.body == original.body
        assert tuple(result.color) == pytest.approx(original.color, abs=1e-4)
        assert result.positions.dtype == np.float32 and result.positions.shape == original.positions.shape
        assert result.indices.dtype == np.uint32 and result.indices.shape == original.indices.shape
        assert np.array_equal(result.positions, original.positions)
        assert np.array_equal(result.indices, original.indices)
    assert [part.body for part in unpacked] == [-1, 0, 1, 2]


def test_scene_payload_layout():
    bodies, parts, view, scene_id = example_scene()

    data = pack_scene(bodies, parts, view, scene_id)

    assert isinstance(data, bytes)
    assert data[:4] == b"QSC1"
    (header_bytes,) = struct.unpack("<I", data[4:8])
    assert header_bytes % 4 == 0
    header, base = split_payload(data)
    assert base % 4 == 0  # so the page can view the blob in place as Float32Array / Uint32Array
    assert set(header) == {"id", "bodies", "parts", "view"}

    end = 0
    for entry, part in zip(header["parts"], parts):
        assert entry["pos"] % 4 == 0
        assert entry["idx"] % 4 == 0
        assert entry["nv"] == len(part.positions)
        assert entry["ni"] == part.indices.size
        assert entry["ni"] % 3 == 0
        assert entry["body"] == part.body
        assert entry["color"] == pytest.approx(list(part.color), abs=1e-4)
        # Positions then indices, back to back, with nothing overlapping the previous part.
        assert entry["pos"] == end
        assert entry["idx"] == entry["pos"] + 12 * entry["nv"]
        end = entry["idx"] + 4 * entry["ni"]
        # Little-endian float32 xyz and uint32 indices sit exactly where the header says.
        positions = np.frombuffer(data, dtype="<f4", count=3 * entry["nv"], offset=base + entry["pos"])
        indices = np.frombuffer(data, dtype="<u4", count=entry["ni"], offset=base + entry["idx"])
        assert np.array_equal(positions.reshape(-1, 3), part.positions)
        assert np.array_equal(indices, part.indices)
        assert indices.max() < entry["nv"]
    assert len(data) == base + end


def test_header_is_padded_to_four_bytes_whatever_its_length():
    part = shifted_box((0.1, 0.2, 0.3), (0, 0, 0), 0, (0.5, 0.5, 0.5))
    lengths = set()
    for extra in range(8):
        bodies = ["/World/Body" + "x" * extra]
        data = pack_scene(bodies, [part], {"eye": [0, 0, 1]}, 7)
        (header_bytes,) = struct.unpack("<I", data[4:8])
        lengths.add(header_bytes)
        assert header_bytes % 4 == 0
        assert len(data) == 8 + header_bytes + 8 * 12 + 36 * 4
        raw = data[8 : 8 + header_bytes]
        assert raw.rstrip(b" ").endswith(b"}") and len(raw) - len(raw.rstrip(b" ")) < 4
        header, unpacked = unpack_scene(data)
        assert header["bodies"] == bodies
        assert np.allclose(unpacked[0].positions, part.positions)
        assert np.array_equal(unpacked[0].indices, part.indices)
    assert len(lengths) >= 2  # the names really did cross a padding boundary


def test_pack_converts_wider_dtypes():
    points, triangles = box_mesh((0.1, 0.2, 0.3))
    assert points.dtype == np.float64 and triangles.dtype == np.int64
    data = pack_scene(["/World/Box"], [Part(0, (1.0, 0.5, 0.25), points, triangles.reshape(-1))], {}, 1)
    header, (part,) = unpack_scene(data)
    assert header["parts"][0]["nv"] == 8 and header["parts"][0]["ni"] == 36
    assert part.positions.dtype == np.float32 and part.indices.dtype == np.uint32
    assert np.allclose(part.positions, points)
    assert np.array_equal(part.indices, triangles.reshape(-1))
    assert tuple(part.color) == (1.0, 0.5, 0.25)


def test_empty_scene_round_trip():
    data = pack_scene([], [], {}, 0)
    assert data[:4] == b"QSC1"
    header, parts = unpack_scene(data)
    assert header == {"id": 0, "bodies": [], "parts": [], "view": {}}
    assert parts == []


def test_scene_id_and_non_ascii_names_survive():
    part = shifted_box((0.1, 0.1, 0.1), (0, 0, 0), 0, (0.5, 0.5, 0.5))
    bodies = ["/World/Kegel_äöü", "/World/ボール"]
    data = pack_scene(bodies, [part], {"eye": [0, 0, 1]}, 0x7FFFFFFF)
    (header_bytes,) = struct.unpack("<I", data[4:8])
    assert header_bytes % 4 == 0  # padding counts bytes, not characters
    header, _ = unpack_scene(data)
    assert header["id"] == 0x7FFFFFFF
    assert header["bodies"] == bodies


def test_bad_magic_raises():
    bodies, parts, view, scene_id = example_scene()
    data = pack_scene(bodies, parts, view, scene_id)
    for bad in (b"QSC2" + data[4:], b"XXXX" + data[4:], data[1:], b"", b"QSC", gzip.compress(data)):
        with pytest.raises(ValueError):
            unpack_scene(bad)


# ---------------------------------------------------------------------- rigid_pose


def test_identity_pose():
    pose = rigid_pose(np.eye(4))
    assert pose.shape == (7,)
    assert np.allclose(pose, [0, 0, 0, 0, 0, 0, 1])


def test_pose_translation_comes_from_the_last_row():
    matrix = np.eye(4)
    matrix[3, :3] = [1.5, -2.0, 0.25]
    assert np.allclose(np.array([0.0, 0.0, 0.0, 1.0]) @ matrix, [1.5, -2.0, 0.25, 1.0])
    assert np.allclose(rigid_pose(matrix), [1.5, -2.0, 0.25, 0, 0, 0, 1])


def test_pose_of_a_known_rotation():
    # A quarter turn about +Z takes +X to +Y; as a row-vector matrix that is the transpose of rot_z.
    matrix = row_matrix(rot_z(math.pi / 2), (0.3, 0.0, 1.0))
    assert np.allclose(np.array([1.0, 0.0, 0.0, 1.0]) @ matrix, [0.3, 1.0, 1.0, 1.0])
    half = math.sqrt(0.5)
    assert np.allclose(rigid_pose(matrix), [0.3, 0.0, 1.0, 0.0, 0.0, half, half])
    # The sign of a small turn shows the matrix was not read as a column-vector one.
    assert np.allclose(rigid_pose(row_matrix(rot_z(0.4), (0, 0, 0)))[3:], [0, 0, math.sin(0.2), math.cos(0.2)])
    assert np.allclose(rigid_pose(row_matrix(rot_z(-0.4), (0, 0, 0)))[3:], [0, 0, -math.sin(0.2), math.cos(0.2)])


def test_pose_matches_quat_to_mat():
    rng = np.random.default_rng(1)
    for _ in range(200):
        quat = random_quat(rng)
        rotation = quat_to_mat(quat)
        translation = rng.uniform(-3.0, 3.0, size=3)
        matrix = row_matrix(rotation, translation)
        # The convention under test: a point transforms as [p, 1] @ M.
        point = rng.normal(size=3)
        assert np.allclose((np.append(point, 1.0) @ matrix)[:3], rotation @ point + translation)

        pose = rigid_pose(matrix)

        assert pose.shape == (7,)
        assert np.allclose(pose[:3], translation)
        assert np.linalg.norm(pose[3:]) == pytest.approx(1.0)
        assert pose[6] >= 0.0
        assert np.allclose(pose[3:], quat, atol=1e-9)
        assert np.allclose(quat_to_mat(pose[3:]), rotation, atol=1e-9)


@pytest.mark.parametrize("scale", [(2.0, 2.0, 2.0), (0.001, 0.001, 0.001), (2.0, 0.5, 3.0), (1.0, 100.0, 0.01)])
def test_pose_ignores_scale(scale):
    rng = np.random.default_rng(2)
    for _ in range(50):
        quat = random_quat(rng)
        rotation = quat_to_mat(quat)
        translation = rng.uniform(-3.0, 3.0, size=3)
        matrix = row_matrix(rotation, translation, scale)
        point = rng.normal(size=3)
        assert np.allclose((np.append(point, 1.0) @ matrix)[:3], rotation @ (scale * point) + translation)

        pose = rigid_pose(matrix)

        assert np.allclose(pose[:3], translation)
        assert np.allclose(quat_to_mat(pose[3:]), rotation, atol=1e-9)
        assert np.allclose(pose, rigid_pose(row_matrix(rotation, translation)), atol=1e-9)


def test_pose_accepts_nested_lists_and_float32():
    matrix = row_matrix(quat_to_mat([0.1, -0.2, 0.3, 0.9]), (0.5, 0.25, -1.0), (2.0, 2.0, 2.0))
    expected = rigid_pose(matrix)
    assert np.allclose(rigid_pose(matrix.tolist()), expected)
    assert np.allclose(rigid_pose(matrix.astype(np.float32)), expected, atol=1e-6)
    # The pose fits the float32 row the stream stores it in.
    row = np.zeros(7, dtype=np.float32)
    row[:] = expected
    assert np.allclose(row, expected, atol=1e-6)
