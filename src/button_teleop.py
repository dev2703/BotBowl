"""
Correct the button-press failure modes yourself with a Meta Quest controller.

    # once per session, after any antioch.yaml change: the quest route needs a new session
    uv run antioch session new --idle-timeout 2h

    # terminal A: play each failure, then hand you the arm at the supervisor's takeover
    uv run antioch service exec --stream -- python src/button_teleop.py --modes all

    # terminal B: forward the Quest port to this machine (USB binding shown)
    uv run antioch service ports --bind sim.quest=127.0.0.1:8765
    uv run antioch service ports --serve
    adb reverse tcp:8765 tcp:8765        # then open http://localhost:8765 on the Quest

    # no headset: drive the arm with the scripted fake Quest instead
    uv run antioch service exec -- python src/button_teleop.py --free_drive --max_seconds 120
    uv run python tools/fake_quest.py --url ws://127.0.0.1:8765/ws \\
        --camera_eye -0.30 -0.62 1.55 --camera_target 0.24 0.0 0.80

Each episode resets the digital cousin of the real rig (src/button_cousins.py),
replays one failure mode in real time as the failing policy, and the same
supervisor as the scripted runs detects it. At that frame the arm is yours:
squeeze the grip to clutch (release and re-squeeze after the takeover buzz),
move your hand to move the jaw tip, and pull the trigger to close the jaws.
Press the asked e-stop down and let it come back up; the episode ends and
saves on its own. B gives up on an episode, A pauses. The J4 feedback-loss
mode still goes through the safe stop before you get the arm.

Frames are recorded exactly like the scripted shards, with
``sim.control_source`` 4 (``teleop``) from the takeover on, into
``--out``/data.parquet and episodes.json; src/alloy_telemetry.py converts the
folder for Alloy with ``--artifacts``. The 3D scene is sent to the headset as
in E-Slopper's record_quest.py (src/teleop/README.md); with ``--no_scene`` the
operator watches the Mission Control stream, which shows the overview camera.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import antioch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent / "teleop"))

import button_cousins as bc  # noqa: E402

OVERVIEW_EYE = [-0.30, -0.62, 1.55]
OVERVIEW_TARGET = [0.24, 0.0, 0.80]


def rotvec_quat(v: list[float]) -> list[float]:
    """
    A rotation vector as an XYZW quaternion.

    :param v: Axis times angle, radians.
    :return: The quaternion.
    """

    angle = math.sqrt(sum(c * c for c in v))
    if angle < 1e-9:
        return [0.0, 0.0, 0.0, 1.0]
    return bc.quat_axis_angle(list(v), angle)


class QuestTakeover:
    """
    Hands the arm to the Quest operator at the supervisor's takeover.

    Drives the same jaw-tip IK as the scripted expert: each control tick the
    device returns a clamped delta toward the operator's clutched target, in
    the arm base frame, measured from the tip pose ``ee_pose`` reports. The
    correction ends when the asked e-stop has been pressed most of its stroke
    and has come back up, when the operator presses B, or at the timeout.
    """

    control = bc.CONTROL["teleop"]
    time_limited = False

    def __init__(self, device: Any, rig: bc.Rig, control_hz: float, timeout_s: float, events: deque[str]) -> None:
        self.device, self.rig = device, rig
        self.every = max(1, round(1.0 / (control_hz * rig.dt)))
        self.timeout_s = timeout_s
        self.events = events
        self.give_up = False
        self.context: bc.TakeoverContext | None = None
        self.outcome: str | None = None

    def ee_pose(self) -> tuple[Any, Any]:
        """
        The frame the device's deltas apply to: jaw tip position and gripper orientation, base frame.

        :return: (position, quaternion XYZW) as numpy arrays.
        """

        import numpy as np

        return np.array(self.rig.tip_base(), dtype=float), np.array(self.rig.gripper_quat(), dtype=float)

    def begin(self, rig: bc.Rig, context: bc.TakeoverContext) -> None:
        """
        Give the operator the arm where it is now.

        :param rig: The built scene.
        :param context: The episode's target and configuration.
        """

        self.context = context
        self.tick = 0
        self.tip = rig.tip_base()
        self.quat = rig.gripper_quat()
        self.grip = context.start_grip
        self.bias = [0.0, 0.0, 0.0]
        self.pressed = False
        self.give_up = False
        self.outcome = None
        # The operator must release the grip and squeeze again before the arm follows.
        self.device.prepare_takeover(gripper_closed=False)
        self.device.set_running(True)
        self.events.append("takeover")

    def step(self, rig: bc.Rig, t: float) -> tuple[str, bool]:
        """
        Command the arm from the operator's latest input.

        :param rig: The built scene.
        :param t: Seconds since the takeover.
        :return: The phase label and whether the correction is finished.
        """

        assert self.context is not None
        if self.tick % self.every == 0:
            command = self.device.advance().tolist()
            ee_pos, ee_quat = self.ee_pose()
            self.tip = [float(ee_pos[i] + command[i]) for i in range(3)]
            self.quat = bc.quat_mul(rotvec_quat(command[3:6]), [float(v) for v in ee_quat])
            self.grip = 0.0 if command[6] < 0 else self.context.start_grip
        self.tick += 1
        # Hold the operator's aim against gravity sag, as the scripted expert does.
        measured = rig.tip_base()
        gain = self.context.cousins["expert"]["integral_gain"]
        self.bias = [max(-0.05, min(0.05, b + gain * rig.dt * (w - m))) for b, w, m in zip(self.bias, self.tip, measured, strict=True)]
        rig.command_tip([w + b for w, b in zip(self.tip, self.bias, strict=True)], self.quat, self.grip)

        depth = {side: value - self.context.rest[side] for side, value in rig.plungers_mm().items()}
        travel = self.context.layout.travel_m * 1000.0
        if depth[self.context.target] >= self.context.cousins["supervisor"]["actuated_fraction"] * travel:
            self.pressed = True
        if self.pressed and depth[self.context.target] < 1.0:
            self.outcome = "pressed_and_released"
        elif self.give_up:
            self.outcome = "operator_gave_up"
        elif t > self.timeout_s:
            self.outcome = "timeout"
        telemetry = self.device.telemetry()
        label = "teleop_" + ("engaged" if telemetry["engaged"] else "paused" if not self.device.running else "clutch_released")
        return label, self.outcome is not None

    def judged(self, label: str, t: float) -> bool:
        """
        Count button depths after the first half second, once the arm's momentum has settled.

        :param label: The current phase label.
        :param t: Seconds since the takeover.
        :return: True to count now.
        """

        return t > 0.5


def main() -> None:
    """
    Serve the Quest, then play and hand over each failure mode in turn.
    """

    parser = argparse.ArgumentParser(description="Quest teleop corrections for the button-press failure modes")
    parser.add_argument("--modes", default="all", help="Comma-separated failure modes, or all")
    parser.add_argument("--rounds", type=int, default=1, help="Times to go through the modes")
    parser.add_argument("--seed", type=int, default=601)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--hand", default="right", choices=["right", "left"])
    parser.add_argument("--motion_scale", type=float, default=1.0, help="Robot metres per hand metre; 0.5 for finer control")
    parser.add_argument("--control_hz", type=float, default=30.0, help="How often the controller is read")
    parser.add_argument("--takeover_timeout", type=float, default=90.0, help="Seconds the operator gets per correction")
    parser.add_argument("--camera_eye", type=float, nargs=3, default=OVERVIEW_EYE)
    parser.add_argument("--camera_target", type=float, nargs=3, default=OVERVIEW_TARGET)
    parser.add_argument("--no_scene", action="store_true", help="Do not send the 3D scene to the headset")
    parser.add_argument("--scene_max_extent", type=float, default=10.0)
    parser.add_argument("--width", type=int, default=640, help="Onboard camera width recorded; 0 for none")
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--out", type=Path, default=None, help="Dataset folder (default datasets/teleop/<time>)")
    parser.add_argument("--free_drive", action="store_true", help="No failures: the operator drives from the start (for tools/fake_quest.py)")
    parser.add_argument("--max_seconds", type=float, default=0.0, help="Stop after this long; 0 runs until the modes are done")
    args = parser.parse_args()

    antioch.start_simulation()
    import numpy as np
    import omni.kit.app
    from isaacsim.core.utils.viewports import set_camera_view
    from quest_device import QuestDevice, QuestDeviceCfg
    from quest_math import view_yaw

    cousins, calibration = bc.load_cousins(), bc.load_calibration()
    cousins["overview_camera"] = {"eye_m": list(args.camera_eye), "target_m": list(args.camera_target)}
    layout = bc.nominal_layout(cousins, calibration)
    starts = calibration["starts"]
    resolution = (args.width, args.height) if args.width and args.height else None
    rig = bc.build_rig(cousins, layout, starts[0]["joint_deg"], resolution)
    set_camera_view(eye=list(args.camera_eye), target=list(args.camera_target), camera_prim_path="/OmniverseKit_Persp")
    app = omni.kit.app.get_app()

    events: deque[str] = deque()
    takeover = None
    device = QuestDevice(
        QuestDeviceCfg(
            port=args.port,
            hand=args.hand,
            motion_scale=args.motion_scale,
            # The base is not rotated, so the camera's heading in the world is its heading in the base frame.
            camera_yaw=view_yaw(tuple(args.camera_eye), tuple(args.camera_target)),
            world_yaw=0.0,
            action_scale=1.0,
            sim_device=str(rig.device),
            # Keep the clutched target inside the reachable box in front of the arm (base frame).
            workspace_min=(0.15, -0.30, 0.03),
            workspace_max=(0.60, 0.30, 0.45),
        ),
    )
    takeover = QuestTakeover(device, rig, args.control_hz, args.takeover_timeout, events)
    device.set_ee_pose_fn(takeover.ee_pose)
    device.add_callback("RESET", lambda: setattr(takeover, "give_up", True))
    server = device.server
    print(f"[teleop] serving the Quest page and WebSocket on port {args.port}", flush=True)

    scene = None
    if not args.no_scene:
        try:
            from scene_export import SceneStream

            scene = SceneStream(SimpleNamespace(scene=rig.scene, sim=rig.simulation), view={"eye": list(args.camera_eye), "target": list(args.camera_target)}, max_extent=args.scene_max_extent)
            server.set_scene(scene.payload, scene.payload_gzip)
            print(f"[teleop] headset scene: {scene.summary()}", flush=True)
        except Exception as error:  # noqa: BLE001 — teleop works without the 3D view
            scene = None
            print(f"[teleop] WARNING: no 3D scene for the headset ({error!r}); watch Mission Control", flush=True)

    counts = {"ok": 0, "failed": 0}
    state: dict[str, Any] = {"mode": None, "target": None, "phase": "idle", "plunger_mm": [0.0, 0.0], "episode": 0}
    clock = {"wall0": time.monotonic(), "sim0": 0.0, "last_status": 0.0, "last_render": 0.0, "last_pose": 0.0}
    deadline = time.monotonic() + args.max_seconds if args.max_seconds > 0 else math.inf

    def status(event: str | None = None) -> dict[str, Any]:
        return {"type": "status", "running": device.running, "ee": [round(v, 4) for v in rig.tip_base()], "event": event, "failed_saved": True, "recovery": None, "has_actions": True, **counts, **state, **device.telemetry()}

    def tick(sim_t: float) -> None:
        """Real-time pacing, the operator's view, and status, once per physics step."""
        now = time.monotonic()
        if now - clock["last_render"] >= 1.0 / 30.0:
            app.update()  # the Mission Control stream
            clock["last_render"] = now
        if scene is not None and now - clock["last_pose"] >= 1.0 / 30.0:
            server.broadcast_binary(scene.pose_message())
            clock["last_pose"] = now
        while events:
            server.broadcast(status(events.popleft()))
            clock["last_status"] = now
        if now - clock["last_status"] > 0.2:
            server.broadcast(status())
            clock["last_status"] = now
        ahead = clock["wall0"] + (sim_t - clock["sim0"]) - time.monotonic()
        if ahead > 0:
            time.sleep(ahead)
        if time.monotonic() > deadline:
            raise TimeoutError

    if args.free_drive:
        # Drive from the start pose with no failure: the check tools/fake_quest.py runs.
        rig.reset(starts[0]["joint_deg"])
        rest = rig.plungers_mm()
        context = bc.TakeoverContext("left", layout, cousins, calibration, "free_drive", bc.gripper_m(starts[0]["joint_deg"][6]), rest)
        takeover.timeout_s = math.inf
        takeover.begin(rig, context)
        device.set_running(False)  # the operator starts with A, as in record_quest.py
        state.update(mode="free_drive", phase="teleop")
        t = 0.0
        try:
            while app.is_running():
                _, done = takeover.step(rig, t)
                rig.advance(render=False)
                if takeover.give_up:
                    counts["failed"] += 1
                    events.append("reset")
                    rig.reset(starts[0]["joint_deg"])
                    takeover.begin(rig, context)
                    device.set_running(True)
                t += rig.dt
                tick(t)
        except (TimeoutError, KeyboardInterrupt):
            pass
        print(f"[teleop] free drive ended: {counts}", flush=True)
        server.stop()
        return

    modes = list(cousins["failures"]) if args.modes == "all" else [m.strip() for m in args.modes.split(",")]
    out = args.out or PROJECT_ROOT / "datasets" / "teleop" / time.strftime("%Y%m%d-%H%M%S")
    recorded: list[tuple[int, list[bc.Frame], dict[str, Any]]] = []
    infos: list[dict[str, Any]] = []
    episode = 0
    try:
        for round_index in range(args.rounds):
            for k, mode in enumerate(modes):
                rng = np.random.default_rng([args.seed, round_index, k])
                target = bc.SIDES[(round_index * len(modes) + k) % 2]
                start = starts[int(np.random.default_rng([args.seed, round_index, k, 7]).integers(len(starts)))]
                state.update(mode=mode, target=target, episode=episode, phase="policy")
                events.append("episode_start")
                print(f"[teleop] episode {episode}: {mode}, press the {target} e-stop once the arm is yours", flush=True)
                clock.update(wall0=time.monotonic(), sim0=0.0)

                def on_step(s: dict[str, Any]) -> None:
                    state["phase"] = s["label"]
                    state["plunger_mm"] = [round(s["depth_mm"]["left"], 1), round(s["depth_mm"]["right"], 1)]
                    tick(s["t"])

                device.set_running(False)
                frames, info = bc.run_episode(rig, cousins, calibration, layout, mode, target, start, rng, resolution is not None, takeover_with=takeover, on_step=on_step)
                info.update(episode_index=episode, shard=-1, operator="quest", teleop_outcome=takeover.outcome, layout={"centres_m": layout.centres, "head_top_m": round(layout.head_top_m, 4), "travel_mm": round(layout.travel_m * 1000.0, 2)})
                if info["corrected"]:
                    counts["ok"] += 1
                else:
                    counts["failed"] += 1
                events.append("success" if info["corrected"] else "failure")
                print(f"[teleop] episode {episode} {mode}: takeover {(info['takeover'] or {}).get('reason')}, {takeover.outcome}, corrected={info['corrected']}", flush=True)
                recorded.append((episode, frames, info))
                infos.append(info)
                episode += 1
                # Save after every episode, so a stop keeps what was done.
                bc.write_shard(out / "data.parquet", recorded, cousins["simulation"]["record_hz"])
                (out / "episodes.json").write_text(json.dumps(infos, indent=1, default=str))
    except (TimeoutError, KeyboardInterrupt):
        print("[teleop] stopped", flush=True)
    print(f"[teleop] {counts['ok']} corrected, {counts['failed']} not; saved to {out}", flush=True)
    server.stop()


if __name__ == "__main__":
    main()
