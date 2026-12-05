"""
Record teleoperated demonstrations with a Meta Quest on an Antioch session.

The Quest only sends controller poses (a few KB/s) through one forwarded TCP
port. The headset draws the scene itself in 3D from geometry it downloads once
and body poses sent every step, so the operator stands inside the environment;
Mission Control's stream shows the same scene on a screen. Episodes go
to an Isaac Lab HDF5 dataset in the same format as Isaac Lab's
``scripts/tools/record_demos.py``, so replay, Mimic annotation and generation
work unchanged.

On the session (from the repository root):

    uv run antioch service exec --stream -- python src/teleop/record_quest.py \
        --task Isaac-Stack-Cube-Franka-IK-Rel-v0 --dataset_file datasets/quest/franka_stack.hdf5

On the machine next to the headset (laptop or Jetson), forward the port and
connect the Quest over USB (shown) or Wi-Fi (``tools/lan_relay.py``):

    uv run antioch service ports --bind sim.quest=127.0.0.1:8765
    uv run antioch service ports --serve
    adb reverse tcp:8765 tcp:8765        # then open http://localhost:8765 on the Quest

See docs/teleop/README.md for the venue runbook.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import signal
import sys
import time
from collections import deque
from pathlib import Path

import antioch

# Sibling modules (quest_device, quest_math, quest_server) import by name, and
# `--register` modules resolve from src/.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))


def parse_args() -> argparse.Namespace:
    """
    Parse the command line.

    :return: Parsed arguments.
    """

    parser = argparse.ArgumentParser(description="Record Isaac Lab demonstrations with a Meta Quest")
    parser.add_argument("--task", default="Isaac-Stack-Cube-Franka-IK-Rel-v0", help="Registered Isaac Lab task ID")
    parser.add_argument(
        "--register",
        action="append",
        default=[],
        help="Python module to import before parsing the task, e.g. one that registers the B601 tasks (repeatable)",
    )
    parser.add_argument("--dataset_file", default="datasets/quest/demos.hdf5", help="HDF5 file for successful episodes")
    parser.add_argument("--num_demos", type=int, default=0, help="Stop after this many successes; 0 runs until stopped")
    parser.add_argument("--num_success_steps", type=int, default=10, help="Consecutive success steps that end a demo")
    parser.add_argument("--export_failed", action="store_true", help="Also save reset attempts to <dataset>_failed.hdf5")
    parser.add_argument("--episode_recovery", action="store_true", help="Pause on failure and enable rewind and takeover")
    parser.add_argument("--recovery_source", type=Path, help="Also review a previous failed HDF5 dataset for this task")
    parser.add_argument(
        "--step_hz",
        type=float,
        default=0.0,
        help="Environment steps per wall-clock second; 0 runs in real time (1 / the task's step_dt)",
    )
    parser.add_argument(
        "--render_interval",
        type=int,
        default=0,
        help="Physics steps per render; 0 renders once per environment step (the task's decimation)",
    )
    parser.add_argument("--port", type=int, default=8765, help="Port of the `quest` route in antioch.yaml")
    parser.add_argument("--hand", choices=["right", "left"], default="right", help="Controller that drives the arm")
    parser.add_argument("--motion_scale", type=float, default=1.0, help="Robot metres per controller metre")
    parser.add_argument("--arm_term", default="arm_action", help="Name of the IK-Rel action term")
    parser.add_argument(
        "--device",
        default="cpu",
        help="Simulation device. One environment steps faster on cpu than on the GPU pipeline (29 vs 52 ms per step)",
    )
    parser.add_argument("--camera_eye", type=float, nargs=3, default=(-0.45, 0.55, 0.95), help="Viewer camera position (world)")
    parser.add_argument("--camera_target", type=float, nargs=3, default=(0.5, 0.0, 0.05), help="Viewer camera target (world)")
    parser.add_argument(
        "--renderer_quality", choices=["performance", "balanced", "quality"], default="performance", help="Stream preset"
    )
    parser.add_argument("--max_seconds", type=float, default=0.0, help="Exit after this long; 0 runs until stopped")
    parser.add_argument(
        "--no_scene",
        action="store_true",
        help="Do not send the scene to the headset; it then shows only the status panel over passthrough",
    )
    parser.add_argument(
        "--scene_max_extent",
        type=float,
        default=10.0,
        help="Leave geometry larger than this many metres, such as a ground plane, out of the headset scene",
    )
    return parser.parse_args()


class RateLimiter:
    """
    Paces the loop to a fixed rate.

    :param hz: Target loop rate.
    """

    def __init__(self, hz: float) -> None:
        self.period = 1.0 / hz
        self.next_time = time.monotonic() + self.period

    def sleep(self) -> None:
        """
        Wait for the next tick; after a stall, skip missed ticks instead of sprinting to catch up.
        """

        remaining = self.next_time - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        self.next_time += self.period
        if self.next_time < time.monotonic():
            self.next_time = time.monotonic() + self.period


class Ema:
    """
    Exponential moving average, for loop timings and counts.
    """

    def __init__(self) -> None:
        self.value: float | None = None

    def add(self, sample: float) -> None:
        self.value = sample if self.value is None else 0.9 * self.value + 0.1 * sample

    def __format__(self, spec: str) -> str:
        return format(self.value if self.value is not None else float("nan"), spec)


def main() -> None:
    """
    Start the simulator, serve the Quest page, and record until stopped.
    """

    args = parse_args()
    args.episode_recovery |= args.recovery_source is not None
    args.export_failed |= args.episode_recovery
    antioch.start_simulation(antioch.SimulationConfig(renderer_quality=args.renderer_quality))

    import gymnasium as gym
    import torch  # pyright: ignore[reportMissingImports] — the Isaac Lab engine ships torch
    from isaacsim.core.utils.viewports import set_camera_view

    import isaaclab_tasks  # noqa: F401 — registers the stock tasks
    from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointAction
    from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
    from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
    from isaaclab.managers import DatasetExportMode
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    with contextlib.suppress(ImportError):
        import isaaclab_mimic.envs  # noqa: F401 — registers the Mimic task variants

    for module in args.register:
        importlib.import_module(module)

    from quest_device import QuestDevice, QuestDeviceCfg
    from quest_math import quat_to_mat, view_yaw

    original = Path(args.dataset_file).with_suffix(".hdf5")
    original.parent.mkdir(parents=True, exist_ok=True)
    dataset = original
    attempt = 0
    stamp = time.strftime('%Y%m%d-%H%M%S')
    # Either half of a previous recording may have been copied or removed independently.
    while any(path.exists() for path in (
        dataset, dataset.with_name(f"{dataset.stem}_failed.hdf5"),
        dataset.with_suffix(".session.json"), dataset.with_suffix(".corrections.jsonl"),
    )):
        attempt += 1
        serial = f"_{attempt}" if attempt > 1 else ""
        dataset = original.with_name(f"{original.stem}_{stamp}{serial}.hdf5")
    if dataset != original:
        print(f"[quest] {args.dataset_file} exists; writing to {dataset} instead")
    failed_dataset = dataset.with_name(f"{dataset.stem}_failed.hdf5")

    # ---------------------------------------------------------------- environment, as record_demos.py configures it
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    env_cfg.env_name = args.task.split(":")[-1]
    success_term = None
    if getattr(env_cfg.terminations, "success", None) is not None:
        success_term = env_cfg.terminations.success
        env_cfg.terminations.success = None
    else:
        print("[quest] WARNING: the task has no `success` termination; no demo can be marked successful.")
    env_cfg.terminations.time_out = None
    env_cfg.observations.policy.concatenate_terms = False
    # One render per environment step is enough for a ~30 fps stream; stock tasks render every
    # couple of physics steps, which costs several renders per step.
    env_cfg.sim.render_interval = args.render_interval or env_cfg.decimation
    env_cfg.viewer.eye = tuple(args.camera_eye)
    env_cfg.viewer.lookat = tuple(args.camera_target)
    env_cfg.recorders = ActionStateRecorderManagerCfg()
    env_cfg.recorders.dataset_export_dir_path = str(dataset.parent.resolve())
    env_cfg.recorders.dataset_filename = dataset.stem
    env_cfg.recorders.dataset_export_mode = (
        DatasetExportMode.EXPORT_SUCCEEDED_FAILED_IN_SEPARATE_FILES
        if args.export_failed
        else DatasetExportMode.EXPORT_SUCCEEDED_ONLY
    )

    env = gym.make(args.task, cfg=env_cfg).unwrapped
    set_camera_view(eye=list(args.camera_eye), target=list(args.camera_target), camera_prim_path="/OmniverseKit_Persp")

    # Count renders so the loop renders itself only when env.step did not (it depends on the visualizer setup).
    renders = {"count": 0}
    native_render = env.sim.render

    def counted_render(*a, **k):
        renders["count"] += 1
        return native_render(*a, **k)

    env.sim.render = counted_render

    # ---------------------------------------------------------------- action contract
    arm = env.action_manager.get_term(args.arm_term)
    if not isinstance(arm, DifferentialInverseKinematicsAction) or not arm.cfg.controller.use_relative_mode:
        raise SystemExit(f"[quest] action term '{args.arm_term}' must be a relative differential-IK term (an IK-Rel task)")
    if env.action_manager.total_action_dim != 7:
        raise SystemExit(
            f"[quest] expected 7 actions (6 IK-Rel + 1 gripper), the task has {env.action_manager.total_action_dim}"
        )
    if args.episode_recovery and (
        getattr(env.scene, "rigid_object_collections", {}) or getattr(env.scene, "surface_grippers", {})
        or getattr(env.scene, "deformable_objects", {})
    ):
        raise SystemExit("[quest] episode recovery currently supports articulations and individual rigid objects.")
    if args.episode_recovery:
        terms = env.action_manager.active_terms
        if len(terms) != 2 or terms[0] != args.arm_term or not isinstance(env.action_manager.get_term(terms[1]), BinaryJointAction):
            raise SystemExit("[quest] episode recovery expects the IK action followed by a binary joint gripper.")

    def ee_pose():
        pos, quat = arm._compute_frame_pose()  # the exact frame the IK term applies deltas to
        return pos[0].detach().cpu().double().numpy(), quat[0].detach().cpu().double().numpy()

    # Camera heading in the robot base frame, so "forward" on the controller moves away from the camera.
    root_quat_w = env.scene[arm.cfg.asset_name].data.root_quat_w
    root_quat = getattr(root_quat_w, "torch", root_quat_w)[0].detach().cpu().double().numpy()
    root_rot = quat_to_mat(root_quat)
    root_yaw = math.atan2(root_rot[1, 0], root_rot[0, 0])
    camera_yaw = view_yaw(args.camera_eye, args.camera_target) - root_yaw

    device = QuestDevice(
        QuestDeviceCfg(
            port=args.port,
            hand=args.hand,
            motion_scale=args.motion_scale,
            camera_yaw=camera_yaw,
            world_yaw=-root_yaw,
            action_scale=arm.cfg.scale,
            sim_device=env.device,
        ),
        ee_pose_fn=ee_pose,
    )
    server = device.server
    recovery = None
    if args.episode_recovery:
        from episode_recovery import EpisodeRecovery

        try:
            recovery = EpisodeRecovery(env, device, dataset, args.recovery_source)
        except (OSError, ValueError, KeyError) as error:
            env.close()
            server.stop()
            antioch.application().close()
            raise SystemExit(f"[quest] could not open recovery archive: {error}") from error
    print(f"[quest] serving the Quest page and WebSocket on port {args.port}")
    print(f"[quest] {device}")

    # ---------------------------------------------------------------- recording state
    # ok: demos that met the success condition (saved). failed: attempts that ended any other way,
    # by B or by the task's own terminations; saved to <name>_failed.hdf5 only with --export_failed.
    counts = {"ok": 0, "failed": 0}
    flags = {"reset": False}
    events: deque[str] = deque()

    def on_start() -> None:
        events.append("started")
        print("[quest] recording started")

    def on_stop() -> None:
        events.append("paused")
        print("[quest] recording paused")

    def on_reset() -> None:
        flags["reset"] = True

    device.add_callback("START", on_start)
    device.add_callback("STOP", on_stop)
    device.add_callback("RESET", on_reset)

    def episode_has_actions() -> bool:
        return "actions" in env.recorder_manager.get_episode(0).data

    def reset_env() -> None:
        env.sim.reset()
        env.recorder_manager.reset()
        env.reset()
        device.reset()

    def export_current(success: bool) -> None:
        env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
        env.recorder_manager.set_success_to_episodes(
            [0], torch.tensor([[success]], dtype=torch.bool, device=env.device)
        )
        env.recorder_manager.export_episodes([0])

    def review_failure(reason: str) -> None:
        if recovery is None:
            return
        index = env.recorder_manager.exported_failed_episode_count() - 1
        name = f"demo_{index}"
        recovery.finish_correction(failed_dataset, name, success=False)
        try:
            recovery.detected_failure(name, reason)
        except (ValueError, OSError, KeyError) as error:
            recovery.error = f"Could not restore failure: {error}"
            print(f"[quest] {recovery.error}", flush=True)
            return
        events.append("failure")

    step_times: deque[float] = deque(maxlen=60)
    timers_ms = {"advance": Ema(), "step": Ema(), "render": Ema()}
    renders_per_step = Ema()

    def status(event: str | None = None) -> dict:
        span = step_times[-1] - step_times[0] if len(step_times) > 1 else 0.0
        return {
            "type": "status",
            "running": device.running,
            "goal": args.num_demos,
            "steps_per_s": round((len(step_times) - 1) / span, 1) if span > 0 else 0.0,
            "ee": [round(float(v), 4) for v in ee_pose()[0]],
            "event": event,
            "failed_saved": args.export_failed,
            "recovery": recovery.status() if recovery else None,
            "has_actions": episode_has_actions(),
            **counts,
            **device.telemetry(),
        }

    success_steps = 0
    started = time.monotonic()
    deadline = started + args.max_seconds if args.max_seconds > 0 else math.inf
    last_status = last_log = 0.0
    # Real time by default, so the arm, the gripper and falling objects move at their true speed.
    step_hz = args.step_hz or 1.0 / env.step_dt
    print(f"[quest] stepping at {step_hz:.1f} Hz on {env.device} (step_dt={env.step_dt:.3f}s)")
    limiter = RateLimiter(step_hz)
    app = antioch.application()

    # Ctrl+C or a cancelled `service exec` must still write the summary and close the dataset. A
    # KeyboardInterrupt that lands while Kit renders is swallowed by Kit's event dispatcher and
    # the process is ended without unwinding, so turn the first signal into a flag the loop
    # checks between steps. A second signal interrupts at once.
    stop = {"requested": False}
    previous_handlers = {}

    def request_stop(signum, frame) -> None:
        if stop["requested"]:
            for number, handler in previous_handlers.items():
                signal.signal(number, handler)
            raise KeyboardInterrupt
        stop["requested"] = True
        print(f"[quest] {signal.Signals(signum).name}: finishing the step, then saving and exiting", flush=True)

    for number in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[number] = signal.signal(number, request_stop)

    reset_env()

    # ---------------------------------------------------------------- the headset's own 3D view
    scene = None
    if not args.no_scene:
        try:
            from scene_export import SceneStream

            t0 = time.perf_counter()
            scene = SceneStream(
                env,
                view={"eye": list(args.camera_eye), "target": list(args.camera_target)},
                max_extent=args.scene_max_extent,
            )
            server.set_scene(scene.payload, scene.payload_gzip)
            print(f"[quest] headset scene: {scene.summary()}, exported in {time.perf_counter() - t0:.1f}s")
            for path in scene.untracked:
                print(f"[quest] headset scene: {path} has no simulation state to follow; drawn where it was authored")
        except Exception as error:  # noqa: BLE001 — recording must work without the 3D view
            scene = None
            print(f"[quest] WARNING: no 3D scene for the headset ({error!r}); it shows the status panel only")

    try:
        with torch.inference_mode():
            while app.is_running() and time.monotonic() < deadline and not stop["requested"]:
                commands = server.recovery_commands()
                was_reviewing = recovery is not None and recovery.reviewing
                restart_requested = False
                if recovery:
                    for command in commands:
                        try:
                            restart_requested |= recovery.command(
                                command, has_actions=episode_has_actions(), reset=reset_env
                            )
                        except (ValueError, OSError, KeyError) as error:
                            recovery.error = str(error)
                        last_status = 0.0

                t0 = time.perf_counter()
                action = device.advance(allow_buttons=not (was_reviewing or (recovery and recovery.reviewing)))
                timers_ms["advance"].add((time.perf_counter() - t0) * 1000.0)
                if restart_requested and device.tracked:
                    device.set_running(True)
                    on_start()

                rendered = False
                if recovery and recovery.correcting and device.running and not device.tracked:
                    device.set_running(False)
                    device.prepare_takeover(device.gripper_closed)
                    events.append("tracking_lost")
                if flags["reset"]:
                    flags["reset"] = False
                    has_actions = episode_has_actions()
                    if has_actions:
                        if args.export_failed:
                            export_current(False)
                        counts["failed"] += 1
                    events.append("reset")
                    print(f"[quest] reset by operator; counts {counts}")
                    success_steps = 0
                    reset_env()
                    if has_actions:
                        review_failure("Marked by operator")
                    elif recovery and recovery.correcting:
                        device.set_running(False)
                        recovery.clear_selection()
                elif device.running:
                    renders_before = renders["count"]
                    t0 = time.perf_counter()
                    _, _, terminated, truncated, _ = env.step(action.unsqueeze(0).repeat(env.num_envs, 1))
                    timers_ms["step"].add((time.perf_counter() - t0) * 1000.0)
                    renders_per_step.add(renders["count"] - renders_before)
                    rendered = renders["count"] > renders_before
                    step_times.append(time.monotonic())

                    if bool(terminated[0]) or bool(truncated[0]):
                        # The task ended the episode itself (e.g. a cube fell) and has already reset and
                        # exported it as unsuccessful; re-anchor so the arm does not chase the old target.
                        counts["failed"] += 1
                        success_steps = 0
                        device.reset()
                        events.append("reset")
                        print(f"[quest] the task ended the attempt; counts {counts}")
                        review_failure("Task termination" if bool(terminated[0]) else "Task time limit")
                        if recovery:
                            rendered = False
                    elif success_term is not None and bool(success_term.func(env, **success_term.params)[0]):
                        success_steps += 1
                        if success_steps >= args.num_success_steps:
                            export_current(True)
                            counts["ok"] += 1
                            if recovery:
                                index = env.recorder_manager.exported_successful_episode_count() - 1
                                recovery.finish_correction(dataset, f"demo_{index}", success=True)
                            events.append("success")
                            print(f"[quest] success: {counts['ok']} demo(s) saved")
                            success_steps = 0
                            reset_env()
                    else:
                        success_steps = 0

                if not rendered:
                    t0 = time.perf_counter()
                    env.sim.render()
                    timers_ms["render"].add((time.perf_counter() - t0) * 1000.0)

                if scene is not None:
                    server.broadcast_binary(scene.pose_message())

                now = time.monotonic()
                while events:
                    server.broadcast(status(events.popleft()))
                    last_status = now
                if now - last_status > 0.2:
                    server.broadcast(status())
                    last_status = now
                if now - last_log > 5.0:
                    s = status()
                    print(
                        f"[quest] t={now - started:6.0f}s running={s['running']} connected={s['connected']} "
                        f"in={s['rate_hz']}/s age={s['age_ms']}ms steps/s={s['steps_per_s']}/{step_hz:.0f} "
                        f"step={timers_ms['step']:.0f}ms render={timers_ms['render']:.0f}ms "
                        f"renders/step={renders_per_step:.1f} advance={timers_ms['advance']:.1f}ms "
                        f"engaged={s['engaged']} immersive={s['immersive']} gripper={s['gripper']} "
                        f"ok={counts['ok']} failed={counts['failed']} "
                        f"ee={s['ee']}",
                        flush=True,
                    )
                    last_log = now

                if args.num_demos > 0 and counts["ok"] >= args.num_demos:
                    print(f"[quest] reached {args.num_demos} demos")
                    break
                limiter.sleep()
    except KeyboardInterrupt:
        pass
    finally:
        if recovery and recovery.correcting and episode_has_actions():
            export_current(False)
            index = env.recorder_manager.exported_failed_episode_count() - 1
            recovery.finish_correction(failed_dataset, f"demo_{index}", success=False)
            counts["failed"] += 1
        summary = {
            "task": args.task,
            "dataset_file": str(dataset),
            "failed_file": str(failed_dataset) if args.export_failed else None,
            "successful": counts["ok"],
            "failed": counts["failed"],
            "failed_saved": args.export_failed,
            "attempts": counts["ok"] + counts["failed"],
            "wall_seconds": round(time.monotonic() - started, 1),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        if recovery:
            summary["successful_corrections"] = recovery.saved
            summary["corrections_file"] = str(recovery.lineage_path) if recovery.lineage_path.exists() else None
        dataset.with_suffix(".session.json").write_text(json.dumps(summary, indent=2))
        print(f"[quest] summary: {json.dumps(summary)}", flush=True)
        env.close()
        server.stop()
        app.close()


if __name__ == "__main__":
    main()
