"""
Pose math for Quest teleoperation: XR-to-robot frame mapping, clutching, and IK-Rel deltas.

Pure numpy with no Isaac imports, so it runs and is tested on a laptop.
Quaternions are (x, y, z, w) everywhere, which is the order WebXR reports
and the order Isaac Lab 3.0 uses.

Frames:
    XR (WebXR ``local-floor``): +Y up, -Z forward (where the operator faced at
    session start), +X right.
    Robot base (Isaac Lab): +Z up, +X forward, +Y left.

The operator holds the grip (squeeze) button to clutch. While clutched, the
end-effector target moves by the controller's motion since the clutch
engaged, rotated so that "forward" is the direction the operator was facing
at that moment and points away from the viewing camera. Released, the target
stays put and the arm holds. Every step the device outputs the remaining
error between target and measured end-effector pose as a clamped IK-Rel
delta, so network jitter and arm lag never accumulate into drift.

When the headset draws the scene itself, the operator stands inside it and
"forward" no longer depends on where they face: the headset reports how it
placed the simulated world in the room (``scene_yaw``) and hand motion maps
through that placement, so the gripper moves exactly the way the hand does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Maps XR axes onto robot-base axes when the operator faces robot +X:
# robot_x = -xr_z (forward), robot_y = -xr_x (left), robot_z = xr_y (up).
XR_TO_ROBOT = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """
    Convert an (x, y, z, w) quaternion to a 3x3 rotation matrix.

    :param q: Quaternion, normalised here.
    :return: Rotation matrix.
    """

    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    """
    Convert a 3x3 rotation matrix to an (x, y, z, w) quaternion with w >= 0.

    :param m: Rotation matrix.
    :return: Unit quaternion.
    """

    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[3] >= 0.0 else -q


def mat_to_rotvec(m: np.ndarray) -> np.ndarray:
    """
    Convert a rotation matrix to an axis-angle vector (axis times angle in radians).

    :param m: Rotation matrix.
    :return: Rotation vector with norm in [0, pi].
    """

    x, y, z, w = mat_to_quat(m)
    sin_half = math.sqrt(x * x + y * y + z * z)
    if sin_half < 1e-9:
        return np.zeros(3)
    angle = 2.0 * math.atan2(sin_half, w)
    return np.array([x, y, z]) / sin_half * angle


def rot_y(angle: float) -> np.ndarray:
    """
    Rotation about +Y.

    :param angle: Angle in radians.
    :return: Rotation matrix.
    """

    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(angle: float) -> np.ndarray:
    """
    Rotation about +Z.

    :param angle: Angle in radians.
    :return: Rotation matrix.
    """

    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def xr_heading(quat_xr: np.ndarray) -> float:
    """
    Heading of an XR orientation about the vertical (+Y) axis.

    Zero means facing -Z, the session's initial forward. Pitch and roll are
    ignored, so looking down at the hands does not tilt the mapping.

    :param quat_xr: Orientation in the XR frame.
    :return: Heading in radians.
    """

    forward = quat_to_mat(quat_xr) @ np.array([0.0, 0.0, -1.0])
    return math.atan2(-forward[0], -forward[2])


def view_yaw(eye: tuple[float, float, float], target: tuple[float, float, float]) -> float:
    """
    Heading of a camera's line of sight in the robot base frame, projected onto the ground.

    :param eye: Camera position in the robot base frame.
    :param target: Point the camera looks at.
    :return: Heading in radians about +Z, zero along +X.
    """

    return math.atan2(target[1] - eye[1], target[0] - eye[0])


def clamp_norm(v: np.ndarray, limit: float) -> np.ndarray:
    """
    Scale a vector down so its norm does not exceed the limit.

    :param v: Vector.
    :param limit: Maximum norm; non-positive disables clamping.
    :return: Clamped vector.
    """

    n = float(np.linalg.norm(v))
    if limit > 0.0 and n > limit:
        return v * (limit / n)
    return v


@dataclass
class ClutchMapper:
    """
    Turns clutched controller motion into per-step end-effector deltas in the robot base frame.

    :param motion_scale: Robot metres per controller metre.
    :param camera_yaw: Heading of the viewing camera in the robot base frame; pushing forward
        moves away from the camera.
    :param world_yaw: Heading of the world +X axis in the robot base frame (minus the base's yaw
        in the world). Used only when the headset draws the scene and reports ``scene_yaw``.
    :param max_pos_step: Largest position delta emitted per step, in metres.
    :param max_rot_step: Largest rotation delta emitted per step, in radians.
    :param workspace_min: Optional lower corner of a box the target is kept inside.
    :param workspace_max: Optional upper corner of that box.
    """

    motion_scale: float = 1.0
    camera_yaw: float = 0.0
    world_yaw: float = 0.0
    max_pos_step: float = 0.03
    max_rot_step: float = 0.25
    workspace_min: tuple[float, float, float] | None = None
    workspace_max: tuple[float, float, float] | None = None

    target_pos: np.ndarray | None = field(default=None, init=False)
    target_rot: np.ndarray | None = field(default=None, init=False)
    engaged: bool = field(default=False, init=False)
    _map: np.ndarray = field(default_factory=lambda: np.eye(3), init=False)
    _ctrl0_pos: np.ndarray = field(default_factory=lambda: np.zeros(3), init=False)
    _ctrl0_rot: np.ndarray = field(default_factory=lambda: np.eye(3), init=False)
    _target0_pos: np.ndarray = field(default_factory=lambda: np.zeros(3), init=False)
    _target0_rot: np.ndarray = field(default_factory=lambda: np.eye(3), init=False)

    def reset(self) -> None:
        """
        Forget the target and clutch; the next update holds the measured pose.
        """

        self.target_pos = None
        self.target_rot = None
        self.engaged = False

    def xr_to_robot(self, head_heading: float) -> np.ndarray:
        """
        Rotation taking XR vectors to robot-base vectors for an operator facing the given heading.

        :param head_heading: Operator heading from :func:`xr_heading`.
        :return: Rotation matrix.
        """

        return rot_z(self.camera_yaw) @ XR_TO_ROBOT @ rot_y(-head_heading)

    def scene_to_robot(self, scene_yaw: float) -> np.ndarray:
        """
        Rotation taking XR vectors to robot-base vectors when the headset draws the scene in the room.

        The headset places the world with ``p_xr = rot_y(scene_yaw) @ XR_TO_ROBOT.T @ p_world + t``,
        so this is the inverse of that rotation followed by world-to-base.

        :param scene_yaw: The placement's rotation about the XR vertical axis.
        :return: Rotation matrix.
        """

        return rot_z(self.world_yaw) @ XR_TO_ROBOT @ rot_y(-scene_yaw)

    def update(
        self,
        engaged: bool,
        ctrl_pos: np.ndarray | None,
        ctrl_quat: np.ndarray | None,
        head_quat: np.ndarray | None,
        ee_pos: np.ndarray,
        ee_quat: np.ndarray,
        scene_yaw: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Advance one control step.

        :param engaged: Whether the clutch is held and the controller pose is valid.
        :param ctrl_pos: Controller position in the XR frame.
        :param ctrl_quat: Controller orientation in the XR frame.
        :param head_quat: Headset orientation in the XR frame; None treats the operator as facing -Z.
        :param ee_pos: Measured end-effector position in the robot base frame.
        :param ee_quat: Measured end-effector orientation in the robot base frame.
        :param scene_yaw: How the headset placed the scene (see :meth:`scene_to_robot`); None when the
            operator watches a screen, which maps motion relative to where they face.
        :return: Position delta (m) and rotation delta (axis-angle, rad), base frame, clamped.
        """

        ee_rot = quat_to_mat(ee_quat)
        if self.target_pos is None:
            self.target_pos = np.array(ee_pos, dtype=float)
            self.target_rot = ee_rot.copy()

        engaged = bool(engaged and ctrl_pos is not None and ctrl_quat is not None)
        if engaged:
            ctrl_pos = np.asarray(ctrl_pos, dtype=float)
            ctrl_rot = quat_to_mat(ctrl_quat)
            if not self.engaged:
                # Rising edge: anchor controller and target together so nothing jumps.
                if scene_yaw is not None:
                    self._map = self.scene_to_robot(scene_yaw)
                else:
                    heading = xr_heading(head_quat) if head_quat is not None else 0.0
                    self._map = self.xr_to_robot(heading)
                self._ctrl0_pos, self._ctrl0_rot = ctrl_pos, ctrl_rot
                self._target0_pos, self._target0_rot = self.target_pos.copy(), self.target_rot.copy()
            self.target_pos = self._target0_pos + self.motion_scale * (self._map @ (ctrl_pos - self._ctrl0_pos))
            # A rotation applied in the XR world frame, re-expressed in the robot base frame.
            delta_rot = self._map @ (ctrl_rot @ self._ctrl0_rot.T) @ self._map.T
            self.target_rot = delta_rot @ self._target0_rot
            if self.workspace_min is not None and self.workspace_max is not None:
                self.target_pos = np.clip(self.target_pos, self.workspace_min, self.workspace_max)
        self.engaged = engaged

        dpos = clamp_norm(self.target_pos - np.asarray(ee_pos, dtype=float), self.max_pos_step)
        drot = clamp_norm(mat_to_rotvec(self.target_rot @ ee_rot.T), self.max_rot_step)
        return dpos, drot
