"""
Scene geometry and live body poses for the headset's own 3D view.

The Quest page can draw the simulated scene itself, so the operator stands
inside it instead of watching a video. Two things cross the network:

* once, the scene's triangle meshes (``/scene.bin``, a few megabytes), each
  attached to the rigid body it moves with;
* every control step, one pose per body (28 bytes each).

The headset renders at its own frame rate with its own head tracking, so
network latency delays how the bodies move but never the view.

``triangulate``, the primitive builders and ``pack_scene`` / ``unpack_scene``
are pure numpy and run on a laptop. ``extract_parts`` and ``SceneStream`` need
the simulator; they import ``pxr`` inside the function.

Binary layout of ``/scene.bin`` (little endian)::

    b"QSC1" | uint32 header_bytes | header JSON, space-padded to 4 bytes | blob

The header lists ``bodies`` (prim paths) and ``parts``; each part has the index
of its body (-1 for static geometry in the world frame), a linear RGB
``color``, vertex and index counts, and byte offsets into the blob of its
float32 positions and uint32 triangle indices. A pose message is a binary
WebSocket frame: ``uint32 scene_id`` then ``x y z qx qy qz qw`` float32 per body.
"""

from __future__ import annotations

import gzip
import json
import re
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

MAGIC = b"QSC1"
DEFAULT_COLOR = (0.62, 0.64, 0.67)
# Shader inputs that hold a constant base colour, across OmniPBR, UsdPreviewSurface and OmniGlass.
_COLOR_INPUTS = ("diffuse_color_constant", "diffuseColor", "base_color", "glass_color")


@dataclass
class Part:
    """
    Triangles that move together and share a colour.

    :param body: Index of the rigid body the vertices are expressed in, or -1 for the world frame.
    :param color: Linear RGB in [0, 1].
    :param positions: Vertex positions, shape (N, 3).
    :param indices: Triangle vertex indices, shape (M,) with M a multiple of 3.
    """

    body: int
    color: tuple[float, float, float]
    positions: np.ndarray
    indices: np.ndarray


# ---------------------------------------------------------------------- pure numpy


def triangulate(counts: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Split polygons into triangle fans.

    :param counts: Vertices per face.
    :param indices: Face vertex indices, all faces concatenated.
    :return: Triangles, shape (T, 3), and the face each triangle came from, shape (T,).
    """

    counts = np.asarray(counts, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    if counts.size == 0 or counts.sum() != indices.size:
        return np.zeros((0, 3), dtype=np.int64), np.zeros((0,), dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    triangles, faces = [], []
    for k in range(1, int(counts.max()) - 1):
        selected = np.nonzero(counts > k + 1)[0]
        s = starts[selected]
        triangles.append(np.stack([indices[s], indices[s + k], indices[s + k + 1]], axis=1))
        faces.append(selected)
    if not triangles:
        return np.zeros((0, 3), dtype=np.int64), np.zeros((0,), dtype=np.int64)
    return np.concatenate(triangles), np.concatenate(faces)


def _along_axis(points: np.ndarray, axis: str) -> np.ndarray:
    """
    Re-express points built along +Z so their long axis is ``axis``; cyclic, so handedness is kept.
    """

    if axis == "X":
        return points[:, [2, 0, 1]]
    if axis == "Y":
        return points[:, [1, 2, 0]]
    return points


def box_mesh(half: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """
    An axis-aligned box centred on the origin.

    :param half: Half extents along x, y, z.
    :return: Points (8, 3) and triangles (12, 3).
    """

    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    triangles = [(a, b, c) for a, b, c, d in quads] + [(a, c, d) for a, b, c, d in quads]
    return signs * np.asarray(half, dtype=float), np.array(triangles, dtype=np.int64)


def capsule_mesh(radius: float, height: float, axis: str = "Z", segments: int = 24, rings: int = 8):
    """
    A capsule: a sphere when ``height`` is 0, otherwise two hemispheres joined by a tube.

    :param radius: Radius.
    :param height: Length of the straight section.
    :param axis: Long axis, ``X``, ``Y`` or ``Z``.
    :param segments: Vertices around the axis.
    :param rings: Latitude bands per hemisphere.
    :return: Points and triangles.
    """

    lat = np.linspace(0.0, np.pi / 2, rings + 1)
    # Bottom pole up to the equator, then the equator again shifted up, on to the top pole.
    z = np.concatenate([-np.cos(lat) * radius - height / 2, np.cos(lat[::-1]) * radius + height / 2])
    r = np.concatenate([np.sin(lat), np.sin(lat[::-1])]) * radius
    return _lathe(z, r, axis, segments)


def cylinder_mesh(radius: float, height: float, axis: str = "Z", segments: int = 24, top_radius: float | None = None):
    """
    A capped cylinder, or a cone when ``top_radius`` is 0.

    :param radius: Bottom radius.
    :param height: Length along the axis.
    :param axis: Long axis, ``X``, ``Y`` or ``Z``.
    :param segments: Vertices around the axis.
    :param top_radius: Top radius; the bottom radius when omitted.
    :return: Points and triangles.
    """

    top = radius if top_radius is None else top_radius
    z = np.array([-height / 2, -height / 2, height / 2, height / 2])
    r = np.array([0.0, radius, top, 0.0])
    return _lathe(z, r, axis, segments)


def _lathe(z: np.ndarray, r: np.ndarray, axis: str, segments: int) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    points = np.stack(
        [np.outer(r, np.cos(angles)), np.outer(r, np.sin(angles)), np.repeat(z[:, None], segments, axis=1)], axis=2
    ).reshape(-1, 3)
    triangles = []
    for i in range(len(z) - 1):
        for j in range(segments):
            a, b = i * segments + j, i * segments + (j + 1) % segments
            c, d = a + segments, b + segments
            triangles += [(a, b, d), (a, d, c)]
    return _along_axis(points, axis), np.array(triangles, dtype=np.int64)


def merge_parts(parts: list[Part]) -> list[Part]:
    """
    Join parts that share a body and a colour, so the headset issues one draw call for each.

    :param parts: Parts in any order.
    :return: Merged parts, ordered by body then colour.
    """

    groups: dict[tuple[int, tuple[float, float, float]], list[Part]] = {}
    for part in parts:
        key = (part.body, tuple(round(float(c), 3) for c in part.color))
        groups.setdefault(key, []).append(part)
    merged = []
    for (body, color), members in sorted(groups.items()):
        offsets = np.cumsum([0] + [len(m.positions) for m in members[:-1]])
        merged.append(
            Part(
                body=body,
                color=color,
                positions=np.concatenate([m.positions for m in members]).astype(np.float32),
                indices=np.concatenate([m.indices + o for m, o in zip(members, offsets)]).astype(np.uint32),
            )
        )
    return merged


def pack_scene(bodies: list[str], parts: list[Part], view: dict[str, Any], scene_id: int) -> bytes:
    """
    Serialise a scene for the headset.

    :param bodies: Rigid body prim paths, in pose-message order.
    :param parts: Scene parts.
    :param view: Extra header fields for the client, such as the default camera ``eye`` and ``target``.
    :param scene_id: Identifier repeated in every pose message.
    :return: The ``/scene.bin`` payload.
    """

    blob = bytearray()
    meta = []
    for part in parts:
        positions = np.ascontiguousarray(part.positions, dtype="<f4")
        indices = np.ascontiguousarray(part.indices, dtype="<u4")
        entry = {
            "body": int(part.body),
            "color": [round(float(c), 4) for c in part.color],
            "nv": int(len(positions)),
            "ni": int(indices.size),
            "pos": len(blob),
        }
        blob += positions.tobytes()
        entry["idx"] = len(blob)
        blob += indices.tobytes()
        meta.append(entry)
    header = json.dumps({"id": int(scene_id), "bodies": bodies, "parts": meta, "view": view}, separators=(",", ":"))
    encoded = header.encode()
    encoded += b" " * (-len(encoded) % 4)
    return MAGIC + struct.pack("<I", len(encoded)) + encoded + bytes(blob)


def unpack_scene(data: bytes) -> tuple[dict[str, Any], list[Part]]:
    """
    Parse a ``/scene.bin`` payload.

    :param data: Payload from :func:`pack_scene`.
    :return: The header and the parts.
    """

    if data[:4] != MAGIC:
        raise ValueError("not a scene payload")
    (header_bytes,) = struct.unpack("<I", data[4:8])
    header = json.loads(data[8 : 8 + header_bytes])
    base = 8 + header_bytes
    parts = []
    for entry in header["parts"]:
        positions = np.frombuffer(data, dtype="<f4", count=entry["nv"] * 3, offset=base + entry["pos"]).reshape(-1, 3)
        indices = np.frombuffer(data, dtype="<u4", count=entry["ni"], offset=base + entry["idx"])
        parts.append(Part(entry["body"], tuple(entry["color"]), positions, indices))
    return header, parts


def rigid_pose(matrix: np.ndarray) -> np.ndarray:
    """
    Position and (x, y, z, w) quaternion of a row-vector 4x4 transform, ignoring scale.

    :param matrix: USD-style matrix: ``[p, 1] @ matrix`` transforms a point.
    :return: ``[x, y, z, qx, qy, qz, qw]``.
    """

    from quest_math import mat_to_quat

    rotation = np.asarray(matrix, dtype=float)[:3, :3].T
    rotation = rotation / np.linalg.norm(rotation, axis=0, keepdims=True)
    return np.concatenate([np.asarray(matrix, dtype=float)[3, :3], mat_to_quat(rotation)])


# ---------------------------------------------------------------------- simulator side


def _material_color(material: Any) -> tuple[float, float, float] | None:
    from pxr import Usd, UsdShade

    for prim in Usd.PrimRange(material.GetPrim()):
        if not prim.IsA(UsdShade.Shader):
            continue
        shader = UsdShade.Shader(prim)
        for name in _COLOR_INPUTS:
            shader_input = shader.GetInput(name)
            if not shader_input or shader_input.HasConnectedSource():
                continue
            value = shader_input.Get()
            if value is not None and len(value) >= 3:
                return float(value[0]), float(value[1]), float(value[2])
    return None


def _bound_color(prim: Any) -> tuple[float, float, float] | None:
    from pxr import UsdShade

    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    return _material_color(material) if material else None


def _display_color(prim: Any) -> tuple[float, float, float] | None:
    from pxr import UsdGeom

    attribute = UsdGeom.Gprim(prim).GetDisplayColorAttr()
    value = attribute.Get() if attribute and attribute.HasAuthoredValue() else None
    if value is not None and len(value) > 0:
        return float(value[0][0]), float(value[0][1]), float(value[0][2])
    return None


def _gprim_mesh(prim: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Points and triangles for the analytic shapes Isaac Lab's shape spawners author.
    """

    from pxr import UsdGeom

    if prim.IsA(UsdGeom.Cube):
        half = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0) / 2
        return box_mesh((half, half, half))
    if prim.IsA(UsdGeom.Sphere):
        return capsule_mesh(float(UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0), 0.0)
    for schema, builder in ((UsdGeom.Capsule, "capsule"), (UsdGeom.Cylinder, "cylinder"), (UsdGeom.Cone, "cone")):
        if prim.IsA(schema):
            shape = schema(prim)
            radius = float(shape.GetRadiusAttr().Get() or 1.0)
            height = float(shape.GetHeightAttr().Get() or 2.0)
            axis = str(shape.GetAxisAttr().Get() or "Z")
            if builder == "capsule":
                return capsule_mesh(radius, height, axis)
            return cylinder_mesh(radius, height, axis, top_radius=0.0 if builder == "cone" else None)
    return None


def extract_parts(
    stage: Any,
    env_index: int = 0,
    max_extent: float = 10.0,
    log: Callable[[str], None] = print,
) -> tuple[list[str], list[Part]]:
    """
    Collect the visible geometry of one environment from a USD stage.

    Each mesh is expressed in the frame of the nearest ancestor with a rigid body, so a pose per
    body is enough to animate the scene. Geometry with no rigid body is baked into the world frame.

    :param stage: The USD stage.
    :param env_index: Environment to export; prims of the other ``/World/envs/env_N`` are skipped.
    :param max_extent: Parts larger than this in any direction, such as a ground plane, are skipped.
    :param log: Receives one line per skipped oversized prim.
    :return: Body prim paths and the merged parts.
    """

    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    other_env = re.compile(r"^/World/envs/env_(\d+)(/|$)")
    hidden_purposes = (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy)
    bodies: dict[str, int] = {}
    body_inverse: dict[str, np.ndarray] = {}
    parts: list[Part] = []

    def body_of(prim: Any) -> Any:
        while prim and prim.IsValid() and not prim.IsPseudoRoot():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                return prim
            prim = prim.GetParent()
        return None

    iterator = iter(Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()))
    for prim in iterator:
        path = str(prim.GetPath())
        match = other_env.match(path)
        if (match and int(match.group(1)) != env_index) or path.startswith("/Visuals"):
            iterator.PruneChildren()
            continue
        imageable = UsdGeom.Imageable(prim)
        if not imageable:
            continue
        if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible or imageable.ComputePurpose() in hidden_purposes:
            iterator.PruneChildren()
            continue

        face_groups: list[tuple[tuple[float, float, float] | None, np.ndarray]] = []
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get()
            counts = mesh.GetFaceVertexCountsAttr().Get()
            face_indices = mesh.GetFaceVertexIndicesAttr().Get()
            if points is None or counts is None or face_indices is None or len(points) == 0:
                continue
            points = np.asarray(points, dtype=float)
            triangles, face_of_triangle = triangulate(np.asarray(counts), np.asarray(face_indices))
            for subset in UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets():
                subset_faces = subset.GetIndicesAttr().Get()
                if subset_faces is not None and len(subset_faces) > 0:
                    face_groups.append((_bound_color(subset.GetPrim()), np.asarray(subset_faces, dtype=np.int64)))
        else:
            shape = _gprim_mesh(prim)
            if shape is None:
                continue
            points, triangles = shape
            face_of_triangle = np.arange(len(triangles))
        if len(triangles) == 0 or triangles.max() >= len(points):
            continue

        base_color = _bound_color(prim) or _display_color(prim) or DEFAULT_COLOR
        # -1 marks faces outside every material subset; they take the prim's own colour.
        group_of_face = np.full(int(face_of_triangle.max()) + 1, -1, dtype=np.int64)
        for group, (_, faces) in enumerate(face_groups):
            group_of_face[faces[faces < len(group_of_face)]] = group
        group_of_triangle = group_of_face[face_of_triangle]

        local_to_world = np.array(cache.GetLocalToWorldTransform(prim), dtype=float)
        body = body_of(prim)
        if body is not None:
            body_path = str(body.GetPath())
            if body_path not in bodies:
                rigid = Gf.Matrix4d(cache.GetLocalToWorldTransform(body)).RemoveScaleShear()
                bodies[body_path] = len(bodies)
                body_inverse[body_path] = np.array(rigid.GetInverse(), dtype=float)
            # Row-vector convention: [p, 1] @ local_to_world @ world_to_body.
            transform = local_to_world @ body_inverse[body_path]
            body_index = bodies[body_path]
        else:
            transform = local_to_world
            body_index = -1
        placed = points @ transform[:3, :3] + transform[3, :3]

        for group in np.unique(group_of_triangle):
            selected = triangles[group_of_triangle == group]
            used, inverse = np.unique(selected, return_inverse=True)
            positions = placed[used]
            if np.ptp(positions, axis=0).max() > max_extent:
                log(f"scene export: skipping {path} ({np.ptp(positions, axis=0).max():.0f} m across)")
                continue
            color = (face_groups[group][0] if group >= 0 else None) or base_color
            parts.append(Part(body_index, color, positions, inverse.reshape(-1).astype(np.int64)))

    return list(bodies), merge_parts(parts)


def _as_numpy(value: Any) -> np.ndarray:
    value = getattr(value, "torch", value)
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


class SceneStream:
    """
    The scene payload for one environment and a reader for its live body poses.

    :param env: A manager-based Isaac Lab environment.
    :param view: Header fields for the client; ``eye`` and ``target`` set where the operator starts.
    :param env_index: Environment to show.
    :param max_extent: Parts larger than this are left out.
    """

    def __init__(self, env: Any, view: dict[str, Any], env_index: int = 0, max_extent: float = 10.0) -> None:
        from pxr import Gf, Usd, UsdGeom

        stage = getattr(env.scene, "stage", None) or env.sim.stage
        self.env_index = env_index
        self.scene_id = int(time.time()) & 0x7FFFFFFF
        self.bodies, self.parts = extract_parts(stage, env_index=env_index, max_extent=max_extent)
        static = [part.positions[:, 2].min() for part in self.parts if part.body < 0 and len(part.positions)]
        if static and "floor_z" not in view:
            # The lowest static geometry, such as table legs, stands on the ground.
            view = {**view, "floor_z": round(float(min(static)), 4)}
        self.payload = pack_scene(self.bodies, self.parts, view, self.scene_id)
        self.payload_gzip = gzip.compress(self.payload, compresslevel=6)

        # Bodies an Isaac Lab asset tracks are read from its state every step; the rest keep their authored pose.
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        self._poses = np.zeros((len(self.bodies), 7), dtype=np.float32)
        for row, path in enumerate(self.bodies):
            # Scale and shear are baked into the meshes (see extract_parts), so the pose is the rigid part.
            rigid = Gf.Matrix4d(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).RemoveScaleShear()
            self._poses[row] = rigid_pose(np.array(rigid))
        self._sources: list[tuple[Any, str, str, np.ndarray, np.ndarray]] = []
        self.untracked: list[str] = []
        self._bind(env)

    def _bind(self, env: Any) -> None:
        assets = [*env.scene.articulations.values(), *env.scene.rigid_objects.values()]
        claimed: set[int] = set()
        for asset in assets:
            pattern = re.compile(asset.cfg.prim_path + r"(/.*)?")
            names = list(asset.body_names)
            rows, ids = [], []
            for row, path in enumerate(self.bodies):
                if row in claimed or not pattern.fullmatch(path):
                    continue
                name = path.rsplit("/", 1)[-1]
                if name in names:
                    rows.append(row), ids.append(names.index(name))
                elif len(names) == 1:
                    rows.append(row), ids.append(0)
            if not rows:
                continue
            fields = ("body_link_pos_w", "body_link_quat_w")
            if not hasattr(asset.data, fields[0]):
                fields = ("body_pos_w", "body_quat_w")
            claimed.update(rows)
            self._sources.append((asset.data, *fields, np.array(rows), np.array(ids)))
        self.untracked = [path for row, path in enumerate(self.bodies) if row not in claimed]

    def poses(self) -> np.ndarray:
        """
        Current world pose of every body.

        :return: ``x y z qx qy qz qw`` per body, shape (N, 7), float32. The array is reused between calls.
        """

        for data, pos_field, quat_field, rows, ids in self._sources:
            self._poses[rows, :3] = _as_numpy(getattr(data, pos_field))[self.env_index][ids]
            self._poses[rows, 3:] = _as_numpy(getattr(data, quat_field))[self.env_index][ids]
        return self._poses

    def pose_message(self) -> bytes:
        """
        The current poses as a binary WebSocket payload.

        :return: ``uint32 scene_id`` followed by the float32 poses.
        """

        return struct.pack("<I", self.scene_id) + self.poses().astype("<f4").tobytes()

    def summary(self) -> str:
        """
        One line describing the exported scene.

        :return: Counts and sizes.
        """

        triangles = sum(part.indices.size for part in self.parts) // 3
        return (
            f"{len(self.parts)} parts, {triangles} triangles, {len(self.bodies)} bodies "
            f"({len(self.untracked)} static), {len(self.payload_gzip) / 1e6:.1f} MB gzipped"
        )


__all__ = [
    "Part",
    "SceneStream",
    "box_mesh",
    "capsule_mesh",
    "cylinder_mesh",
    "extract_parts",
    "merge_parts",
    "pack_scene",
    "rigid_pose",
    "triangulate",
    "unpack_scene",
]
