"""
An Isaac Lab teleop device driven by a Meta Quest controller over WebSocket.

It outputs the same 7-element command as Isaac Lab's keyboard and SpaceMouse
devices: an IK-Rel delta pose ``[dx, dy, dz, rx, ry, rz]`` in the robot base
frame followed by a gripper command (+1 open, -1 closed). Any manager-based
task whose actions are a relative differential-IK arm term plus a binary
gripper term accepts it, including Isaac Lab Mimic's IK-Rel tasks.

Controls (right controller by default):
    grip (squeeze) held   clutch: the arm follows the controller
    trigger               close the gripper while pulled
    A                     start / pause recording (START / STOP callbacks)
    B                     discard the attempt and reset (RESET callback)

Import this module only after the simulator has started.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch

from isaaclab.devices.device_base import DeviceBase, DeviceCfg
from isaaclab.utils.configclass import configclass

from quest_math import ClutchMapper, mat_to_quat
from quest_server import QuestServer

EePoseFn = Callable[[], tuple[np.ndarray, np.ndarray]]


class QuestDevice(DeviceBase):
    """
    Meta Quest controller teleoperation through the WebXR page served by :class:`QuestServer`.

    :param cfg: Device configuration.
    :param retargeters: Unused; the device emits robot commands directly.
    :param server: An already-started server; one is started from ``cfg`` when omitted.
    :param ee_pose_fn: Returns the measured end-effector pose ``(pos, quat_xyzw)`` in the robot base
        frame, in the same frame the IK action applies deltas to. With it the arm tracks the clutched
        target without drift; without it the device emits raw controller increments.
    """

    def __init__(
        self,
        cfg: QuestDeviceCfg,
        retargeters: list | None = None,
        server: QuestServer | None = None,
        ee_pose_fn: EePoseFn | None = None,
    ) -> None:
        super().__init__(retargeters)
        self.cfg = cfg
        self._server = server or QuestServer(cfg.host, cfg.port).start()
        self._ee_pose_fn = ee_pose_fn
        self._mapper = ClutchMapper(
            motion_scale=cfg.motion_scale,
            camera_yaw=cfg.camera_yaw,
            world_yaw=cfg.world_yaw,
            max_pos_step=cfg.max_pos_step,
            max_rot_step=cfg.max_rot_step,
            workspace_min=cfg.workspace_min,
            workspace_max=cfg.workspace_max,
        )
        scale = np.broadcast_to(np.asarray(cfg.action_scale, dtype=float), (6,))
        self._inv_scale = 1.0 / scale
        self._callbacks: dict[str, Callable[[], None]] = {}
        self._prev_buttons: dict[str, bool] = {}
        self._gripper_closed = False
        self._match_trigger = False
        self._release_grip = False
        self._running = cfg.teleoperation_active_default
        self._connected = False
        self._immersive = False
        self.tracked = False
        # Without a measured pose, pretend the arm reached the last target exactly.
        self._virtual_ee = (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))

    def __str__(self) -> str:
        return (
            f"QuestDevice on port {self.cfg.port} ({self.cfg.hand} hand)\n"
            "\tgrip held: arm follows controller | trigger: close gripper\n"
            "\tA: start/pause recording | B: discard attempt and reset"
        )

    @property
    def server(self) -> QuestServer:
        return self._server

    @property
    def running(self) -> bool:
        return self._running

    def set_ee_pose_fn(self, fn: EePoseFn | None) -> None:
        """
        Set the measured end-effector pose provider.

        :param fn: Provider, or None for open-loop increments.
        """

        self._ee_pose_fn = fn

    def reset(self) -> None:
        """
        Drop the clutch and target so the next step holds the arm's current pose, and open the gripper.
        """

        self._mapper.reset()
        self._gripper_closed = False
        self._match_trigger = False
        self._release_grip = False
        self._virtual_ee = (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))

    def prepare_takeover(self, gripper_closed: bool) -> None:
        """Hold the recorded grip state until the operator matches it with the trigger."""
        self.reset()
        self._gripper_closed = gripper_closed
        self._match_trigger = True
        self._release_grip = True

    @property
    def gripper_closed(self) -> bool:
        return self._gripper_closed

    def add_callback(self, key: str, func: Callable[[], None]) -> None:
        """
        Bind a callback. ``START``, ``STOP`` and ``RESET`` fire from the A and B buttons.

        :param key: Callback name.
        :param func: Zero-argument function.
        """

        self._callbacks[key.upper()] = func

    def set_running(self, running: bool) -> None:
        """
        Sync the start/pause state when the script changes it (for example after the demo target is reached).

        :param running: Whether recording is active.
        """

        self._running = running

    def telemetry(self) -> dict:
        """
        Connection and control state for status displays.

        :return: Plain-JSON dictionary.
        """

        _, age = self._server.latest()
        return {
            "connected": self._connected,
            "clients": self._server.client_count(),
            "rate_hz": round(self._server.message_rate(), 1),
            "age_ms": None if age == float("inf") else round(age * 1000.0),
            "engaged": self._mapper.engaged,
            "gripper": "closed" if self._gripper_closed else "open",
            "immersive": self._immersive,
            "match_trigger": self._match_trigger,
        }

    def advance(self, *, allow_buttons: bool = True) -> torch.Tensor:
        """
        Read the latest controller state and return the 7-element IK-Rel command.

        :return: ``[dx, dy, dz, rx, ry, rz, gripper]`` on ``cfg.sim_device``, already divided by the
            IK action scale so the arm moves by the intended amount.
        """

        state, age = self._server.latest()
        self._connected = state is not None and age < self.cfg.stale_after_s
        ctrl_pos = ctrl_quat = head_quat = scene_yaw = None
        squeeze = trigger = 0.0
        buttons: dict[str, bool] = {}
        if self._connected:
            ctrl = state.get("ctrl")
            if ctrl and state.get("hand", self.cfg.hand) == self.cfg.hand:
                ctrl_pos = np.asarray(ctrl["pos"], dtype=float)
                ctrl_quat = np.asarray(ctrl["quat"], dtype=float)
            head = state.get("head")
            if head:
                head_quat = np.asarray(head["quat"], dtype=float)
            # Present only while the headset draws the scene itself; motion then maps through its placement.
            if isinstance(state.get("scene_yaw"), (int, float)):
                scene_yaw = float(state["scene_yaw"])
            squeeze = float(state.get("squeeze", 0.0))
            trigger = float(state.get("trigger", 0.0))
            buttons = {k: bool(v) for k, v in (state.get("buttons") or {}).items()}

        self._immersive = scene_yaw is not None
        self.tracked = ctrl_pos is not None
        self._handle_buttons(buttons, allow_buttons)

        # Hysteresis keeps a half-pulled trigger from chattering the gripper.
        if self.tracked or (self._connected and not self._match_trigger):
            if trigger > self.cfg.gripper_close_threshold:
                desired_gripper = True
            elif trigger < self.cfg.gripper_open_threshold:
                desired_gripper = False
            else:
                desired_gripper = self._gripper_closed
            if self._match_trigger:
                matched = (
                    self._gripper_closed and trigger > self.cfg.gripper_close_threshold
                ) or (not self._gripper_closed and trigger < self.cfg.gripper_open_threshold)
                if self._running and matched:
                    self._match_trigger = False
            else:
                self._gripper_closed = desired_gripper
        if self.tracked and squeeze <= 0.5:
            self._release_grip = False

        if self._ee_pose_fn is not None:
            ee_pos, ee_quat = self._ee_pose_fn()
        else:
            ee_pos, ee_quat = self._virtual_ee
        engaged = self._running and not self._release_grip and squeeze > 0.5
        dpos, drot = self._mapper.update(engaged, ctrl_pos, ctrl_quat, head_quat, ee_pos, ee_quat, scene_yaw)
        if self._ee_pose_fn is None:
            self._virtual_ee = (self._mapper.target_pos.copy(), mat_to_quat(self._mapper.target_rot))

        command = np.concatenate([dpos, drot]) * self._inv_scale
        gripper = -1.0 if self._gripper_closed else 1.0
        return torch.tensor([*command, gripper], dtype=torch.float32, device=self.cfg.sim_device)

    def _handle_buttons(self, buttons: dict[str, bool], allow_buttons: bool) -> None:
        pressed = {k for k, down in buttons.items() if down and not self._prev_buttons.get(k, False)}
        self._prev_buttons = buttons
        if not allow_buttons:
            return
        if "a" in pressed:
            self._running = not self._running
            # Re-anchor so resuming never jumps toward a target set while paused.
            self._mapper.reset()
            self._fire("START" if self._running else "STOP")
        if "b" in pressed:
            self._fire("RESET")

    def _fire(self, key: str) -> None:
        callback = self._callbacks.get(key)
        if callback is not None:
            callback()


@configclass
class QuestDeviceCfg(DeviceCfg):
    """
    Configuration for :class:`QuestDevice`.
    """

    host: str = "0.0.0.0"
    """Interface the page and WebSocket listen on inside the sim service."""
    port: int = 8765
    """Port declared as the ``quest`` route in antioch.yaml."""
    hand: str = "right"
    """Controller that drives the arm: ``right`` or ``left``."""
    motion_scale: float = 1.0
    """Robot metres per controller metre."""
    camera_yaw: float = 0.0
    """Heading (rad, robot base frame) of the camera the operator watches; forward moves away from it."""
    world_yaw: float = 0.0
    """Heading (rad) of world +X in the robot base frame; used when the headset draws the scene in 3D."""
    action_scale: float | Sequence[float] = 0.5
    """The IK action term's ``scale``; commands are divided by it."""
    max_pos_step: float = 0.03
    """Largest position delta per control step, in metres."""
    max_rot_step: float = 0.25
    """Largest rotation delta per control step, in radians."""
    workspace_min: tuple[float, float, float] | None = None
    """Optional lower corner of the box the target is clamped to (robot base frame)."""
    workspace_max: tuple[float, float, float] | None = None
    """Optional upper corner of that box."""
    stale_after_s: float = 0.3
    """Controller data older than this counts as disconnected: the arm holds and buttons are ignored."""
    gripper_close_threshold: float = 0.6
    gripper_open_threshold: float = 0.4
    teleoperation_active_default: bool = False
    """Start paused; the operator presses A to begin."""
    class_type: type[DeviceBase] = QuestDevice


__all__ = ["QuestDevice", "QuestDeviceCfg"]
