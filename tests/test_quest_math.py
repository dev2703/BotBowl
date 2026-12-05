"""
Checks for the Quest teleop pose math. Runs on a laptop with numpy only:

    uv run --with pytest pytest tests/test_quest_math.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "teleop"))

from quest_math import (  # noqa: E402
    ClutchMapper,
    mat_to_quat,
    mat_to_rotvec,
    quat_to_mat,
    rot_y,
    rot_z,
    view_yaw,
    xr_heading,
)

IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


def quat_about(axis: str, angle: float) -> np.ndarray:
    s, c = math.sin(angle / 2), math.cos(angle / 2)
    return {"x": np.array([s, 0, 0, c]), "y": np.array([0, s, 0, c]), "z": np.array([0, 0, s, c])}[axis]


def follow(mapper: ClutchMapper, ctrl_path, head=IDENTITY, ee_pos=(0.5, 0.0, 0.3), ee_quat=IDENTITY, settle=60):
    """Drive the mapper along a controller path with an arm that reaches each commanded delta."""
    pos, rot = np.array(ee_pos, dtype=float), quat_to_mat(ee_quat)
    for ctrl_pos, ctrl_quat, engaged in list(ctrl_path) + [ctrl_path[-1]] * settle:
        dpos, drot = mapper.update(engaged, np.array(ctrl_pos), ctrl_quat, head, pos, mat_to_quat(rot))
        pos = pos + dpos
        angle = np.linalg.norm(drot)
        if angle > 1e-12:
            k = drot / angle
            kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            rot = (np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx) @ rot
    return pos, rot


def line(start, end, steps=30, quat=IDENTITY, engaged=True):
    start, end = np.array(start, dtype=float), np.array(end, dtype=float)
    return [(start + (end - start) * i / steps, quat, engaged) for i in range(steps + 1)]


def test_quaternion_matrix_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        q = q if q[3] >= 0 else -q
        assert np.allclose(mat_to_quat(quat_to_mat(q)), q, atol=1e-9)


def test_rotvec_matches_known_rotation():
    assert np.allclose(mat_to_rotvec(rot_z(0.4)), [0, 0, 0.4])
    assert np.allclose(mat_to_rotvec(np.eye(3)), [0, 0, 0])


def test_heading_ignores_pitch():
    assert xr_heading(IDENTITY) == pytest.approx(0.0)
    assert xr_heading(quat_about("y", math.radians(90))) == pytest.approx(math.radians(90))
    looking_down = mat_to_quat(rot_y(0.3) @ quat_to_mat(quat_about("x", -0.8)))
    assert xr_heading(looking_down) == pytest.approx(0.3)


def test_forward_right_up_map_to_robot_axes():
    p0 = (0.0, 1.0, 0.0)
    forward, _ = follow(ClutchMapper(), line(p0, (0.0, 1.0, -0.1)))
    right, _ = follow(ClutchMapper(), line(p0, (0.1, 1.0, 0.0)))
    up, _ = follow(ClutchMapper(), line(p0, (0.0, 1.1, 0.0)))
    assert np.allclose(forward, [0.6, 0.0, 0.3], atol=1e-6)  # XR -Z -> robot +X
    assert np.allclose(right, [0.5, -0.1, 0.3], atol=1e-6)  # XR +X -> robot -Y
    assert np.allclose(up, [0.5, 0.0, 0.4], atol=1e-6)  # XR +Y -> robot +Z


def test_forward_follows_camera_heading():
    mapper = ClutchMapper(camera_yaw=view_yaw((0.5, -1.0, 1.0), (0.5, 0.0, 0.0)))  # camera looks along +Y
    pos, _ = follow(mapper, line((0, 1, 0), (0, 1, -0.1)))
    assert np.allclose(pos, [0.5, 0.1, 0.3], atol=1e-6)


def test_forward_follows_operator_heading():
    facing_left = quat_about("y", math.radians(90))  # operator faces XR -X
    pos, _ = follow(ClutchMapper(), line((0, 1, 0), (-0.1, 1, 0)), head=facing_left)
    assert np.allclose(pos, [0.6, 0.0, 0.3], atol=1e-6)


def test_wrist_yaw_maps_to_robot_yaw():
    path = [((0, 1, 0), quat_about("y", math.radians(30) * i / 20), True) for i in range(21)]
    _, rot = follow(ClutchMapper(), path)
    assert np.allclose(rot, rot_z(math.radians(30)), atol=1e-6)


def test_steps_are_clamped():
    mapper = ClutchMapper(max_pos_step=0.01)
    mapper.update(True, np.array([0, 1, 0.0]), IDENTITY, IDENTITY, np.array([0.5, 0, 0.3]), IDENTITY)
    dpos, _ = mapper.update(True, np.array([0, 1, -0.5]), IDENTITY, IDENTITY, np.array([0.5, 0, 0.3]), IDENTITY)
    assert np.linalg.norm(dpos) == pytest.approx(0.01)


def test_regrip_does_not_jump():
    mapper = ClutchMapper()
    path = line((0, 1, 0), (0, 1, -0.1)) + line((0, 1, -0.1), (0.3, 1.2, 0.2), engaged=False)
    path += line((0.3, 1.2, 0.2), (0.3, 1.2, 0.1))
    pos, _ = follow(mapper, path)
    assert np.allclose(pos, [0.7, 0.0, 0.3], atol=1e-6)  # two 10 cm forward strokes, no jump between


def test_released_clutch_holds_target():
    mapper = ClutchMapper()
    follow(mapper, line((0, 1, 0), (0, 1, -0.1)))
    dpos, drot = mapper.update(False, None, None, None, np.array([0.58, 0.0, 0.3]), IDENTITY)
    assert np.allclose(dpos, [0.02, 0.0, 0.0])  # still servoing to the held target
    assert np.allclose(drot, 0.0)


def test_workspace_clamp():
    mapper = ClutchMapper(workspace_min=(0.2, -0.3, 0.05), workspace_max=(0.65, 0.3, 0.5))
    pos, _ = follow(mapper, line((0, 1, 0), (0, 0.0, -0.5)))
    assert np.allclose(pos, [0.65, 0.0, 0.05], atol=1e-6)


def scene_placement(scene_yaw: float) -> np.ndarray:
    """Rotation the headset page applies to simulator-world vectors to draw them in the XR space."""
    xr_to_world = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    return rot_y(scene_yaw) @ xr_to_world.T


@pytest.mark.parametrize("scene_yaw", [0.0, 0.7, -2.1, math.pi])
@pytest.mark.parametrize("root_yaw", [0.0, 0.9, -1.3])
def test_immersive_hand_motion_matches_the_drawn_scene(scene_yaw, root_yaw):
    # The operator stands inside the scene the headset draws. Moving the hand along a direction
    # drawn in the room must move the gripper along that same direction of the simulated world,
    # whichever way the scene is turned and whichever way the head faces.
    world_move = np.array([0.10, -0.06, 0.04])
    hand_move = scene_placement(scene_yaw) @ world_move
    start = np.array([0.2, 1.1, -0.4])
    mapper = ClutchMapper(world_yaw=-root_yaw, camera_yaw=1.0)
    head = quat_about("y", 2.5)  # must be ignored while the scene is placed
    pos, rot = np.array([0.5, 0.0, 0.3]), np.eye(3)
    for ctrl_pos, ctrl_quat, engaged in line(start, start + hand_move) + [(start + hand_move, IDENTITY, True)] * 60:
        dpos, _ = mapper.update(engaged, np.array(ctrl_pos), ctrl_quat, head, pos, mat_to_quat(rot), scene_yaw)
        pos = pos + dpos
    # The robot base is turned by root_yaw in the world, so base-frame motion is the world motion turned back.
    assert np.allclose(pos - np.array([0.5, 0.0, 0.3]), rot_z(-root_yaw) @ world_move, atol=1e-6)


def test_scene_yaw_none_keeps_the_head_heading_mapping():
    with_none = ClutchMapper(camera_yaw=0.4)
    plain = ClutchMapper(camera_yaw=0.4)
    head = quat_about("y", 0.8)
    pos = np.array([0.5, 0.0, 0.3])
    a = b = pos
    for ctrl_pos, ctrl_quat, engaged in line((0, 1, 0), (0.05, 1.02, -0.08)):
        da, _ = with_none.update(engaged, np.array(ctrl_pos), ctrl_quat, head, a, IDENTITY, None)
        db, _ = plain.update(engaged, np.array(ctrl_pos), ctrl_quat, head, b, IDENTITY)
        a, b = a + da, b + db
    assert np.allclose(a, b)
