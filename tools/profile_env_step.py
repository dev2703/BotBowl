"""
Time where an Isaac Lab environment step spends its time, on an Antioch session.

Builds the task the way src/teleop/record_quest.py does (one env, recorder on,
one render per step), steps it with a constant action, and prints the time per
step of each part: physics, rendering, scene updates, observations, recorder.

    uv run antioch service exec -- python tools/profile_env_step.py --device cuda:0
    uv run antioch service exec -- python tools/profile_env_step.py --device cpu
    uv run antioch service exec -- python tools/profile_env_step.py --render_interval 100000   # no in-step render
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

import antioch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="Isaac-Stack-Cube-Franka-IK-Rel-v0")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--render_interval", type=int, default=0, help="0: once per env step (decimation)")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--no_recorder", action="store_true")
    parser.add_argument("--renderer_quality", default="performance")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    antioch.start_simulation(antioch.SimulationConfig(renderer_quality=args.renderer_quality))

    import gymnasium as gym
    import torch  # pyright: ignore[reportMissingImports]

    import isaaclab_tasks  # noqa: F401
    from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    env_cfg.env_name = args.task
    env_cfg.terminations.time_out = None
    if getattr(env_cfg.terminations, "success", None) is not None:
        env_cfg.terminations.success = None
    env_cfg.observations.policy.concatenate_terms = False
    env_cfg.sim.render_interval = args.render_interval or env_cfg.decimation
    if not args.no_recorder:
        env_cfg.recorders = ActionStateRecorderManagerCfg()
        env_cfg.recorders.dataset_export_dir_path = "/tmp/profile_env_step"
        env_cfg.recorders.dataset_filename = "unused"

    env = gym.make(args.task, cfg=env_cfg).unwrapped
    env.reset()
    print(
        f"[profile] task={args.task} device={env.device} dt={env_cfg.sim.dt} decimation={env_cfg.decimation} "
        f"render_interval={env_cfg.sim.render_interval} is_rendering={env.sim.is_rendering} "
        f"physics_handles_decimation={getattr(env, '_physics_handles_decimation', None)} recorder={not args.no_recorder}",
        flush=True,
    )

    action = torch.zeros(env.action_space.shape, device=env.device)
    action[..., -1] = 1.0  # gripper open

    def run(n: int) -> float:
        start = time.perf_counter()
        for _ in range(n):
            env.step(action)
        return (time.perf_counter() - start) / n

    run(args.warmup)
    plain = run(args.steps)
    print(f"[profile] env.step without instrumentation: {plain * 1e3:.1f} ms  ({1 / plain:.1f} steps/s)", flush=True)

    # Instrument the parts env.step calls. Synchronizing around each one charges GPU work to
    # the call that queued it instead of to whichever later call happens to wait for it.
    cuda = str(env.device).startswith("cuda")
    totals: dict[str, float] = defaultdict(float)
    calls: dict[str, int] = defaultdict(int)

    def timed(name: str, fn):
        def wrapper(*a, **k):
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                if cuda:
                    torch.cuda.synchronize()
                totals[name] += time.perf_counter() - t0
                calls[name] += 1

        return wrapper

    targets = {
        "sim.step (physics)": (env.sim, "step"),
        "sim.render": (env.sim, "render"),
        "scene.write_data_to_sim": (env.scene, "write_data_to_sim"),
        "scene.update": (env.scene, "update"),
        "action.process_action": (env.action_manager, "process_action"),
        "action.apply_action (IK)": (env.action_manager, "apply_action"),
        "observation.compute": (env.observation_manager, "compute"),
        "termination.compute": (env.termination_manager, "compute"),
        "reward.compute": (env.reward_manager, "compute"),
        "recorder.record_pre_step": (env.recorder_manager, "record_pre_step"),
        "recorder.record_post_step": (env.recorder_manager, "record_post_step"),
        "recorder.record_post_physics_decimation_step": (env.recorder_manager, "record_post_physics_decimation_step"),
    }
    for name, (owner, attr) in targets.items():
        if hasattr(owner, attr):
            setattr(owner, attr, timed(name, getattr(owner, attr)))

    instrumented = run(args.steps)
    print(f"[profile] env.step with per-part sync: {instrumented * 1e3:.1f} ms", flush=True)
    accounted = 0.0
    for name, total in sorted(totals.items(), key=lambda kv: -kv[1]):
        per_step = total / args.steps
        accounted += per_step
        print(f"[profile]   {name:<46} {per_step * 1e3:7.2f} ms/step  ({calls[name] / args.steps:.1f} calls/step)")
    print(f"[profile]   {'(not in the parts above)':<46} {(instrumented - accounted) * 1e3:7.2f} ms/step", flush=True)

    env.close()
    antioch.application().close()


if __name__ == "__main__":
    main()
