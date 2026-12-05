"""
Two emergency stops on a table whose top is shaded with a colour gradient,
and the team's B601-RS arm pressing them in turn, configured by
config/estops.yaml.

    antioch service exec -- python src/estop_scene.py
    antioch service exec --stream -- python src/estop_scene.py --seconds 18000
    antioch scenario run estops_press
    antioch scenario run arm_presses_estops

Each e-stop is a two-link articulation: a housing fixed to the world where
it is placed, and a sprung button on a prismatic plunger with the measured
0.9 in stroke. The asset is written as a small USD file and spawned once per
e-stop. Plunger position is 0 fully up and negative when pressed.

The arm presses with its closed jaw tips (``tcp_tip``), tool pointing down.
The tip follows straight segments: hover over a button, push past the
bottom of its stroke, hold, lift, and on to the next. Damped least squares
on the gripper body's world jacobian turns each tip target into joint
targets for the arm's own position drives, so contact force comes from how
far past the bottom the tip is aimed.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import antioch
from estop_assets import (
    INCH,
    CONFIG_PATH,
    EStopPresser,
    build_estop_scene,
    estop_names,
    estop_travel_mm,
    load_config,
    step,
    write_estop_usda,
)

logger = antioch.Logger("estops")


@antioch.scenario(tags=["smoke", "estop"])
def estops_press(
    run: antioch.ScenarioRun,
    seconds: float = antioch.param(1.0, ge=0.2, le=10.0, description="Simulated seconds for each of rest, press and release"),
) -> None:
    """
    Press each emergency stop to the bottom and let it go: the housing must
    stay where it was placed, and the button must travel the measured
    stroke, stop there, and spring back fully up.
    """

    import numpy as np
    import torch  # pyright: ignore[reportMissingImports] — the Isaac Lab engine ships torch

    config = load_config()
    # The arm only stands by here; the buttons are driven through their own plungers.
    simulation, scene, estops, _ = build_estop_scene(config)
    travel_mm = config["estop"]["travel_in"] * INCH * 1000.0
    steps = int(round(seconds / simulation.get_physics_dt()))
    # The first capture of a run returns a frame from before the scene was drawn.
    antioch.capture_viewport()

    def hold(target_m: float) -> list[float]:
        for estop in estops:
            estop.set_joint_position_target_index(target=torch.full_like(estop.data.joint_pos.torch[:, [0]], target_m), joint_ids=[0])
        for _ in range(steps):
            step(simulation, scene)
        return [estop_travel_mm(estop) for estop in estops]

    rest = hold(0.0)
    frame = antioch.capture_viewport()
    if frame is not None:
        logger.image("camera/rest", np.asarray(frame)[:, :, :3])
    # A target past the bottom drives the head into the joint limit, like a palm on the button.
    pressed = hold(-2.0 * travel_mm / 1000.0)
    frame = antioch.capture_viewport()
    if frame is not None:
        logger.image("camera/pressed", np.asarray(frame)[:, :, :3])
    released = hold(0.0)

    for entry, estop, r, p, back in zip(config["estops"], estops, rest, pressed, released, strict=True):
        name = entry["name"]
        base = [float(v) for v in estop.data.root_pos_w.torch[0]]
        drift = math.dist(base, (entry["xy_m"][0], entry["xy_m"][1], config["table"]["size_m"][2]))
        run.add_result(f"{name}_base_drift_mm", round(drift * 1000.0, 2))
        run.add_result(f"{name}_rest_mm", round(r, 2))
        run.add_result(f"{name}_pressed_mm", round(p, 2))
        run.add_result(f"{name}_released_mm", round(back, 2))
        run.check(f"{name} housing stayed where it was placed", drift < 0.002, detail=f"base drift {drift * 1000.0:.2f} mm")
        run.check(f"{name} rests fully up", abs(r) < 1.0, detail=f"{r:.2f} mm")
        run.check(f"{name} travels {travel_mm:.1f} mm and stops", abs(p + travel_mm) < 0.5, detail=f"bottomed at {p:.2f} mm")
        run.check(f"{name} springs back up", abs(back) < 1.0, detail=f"{back:.2f} mm after release")


@antioch.scenario(tags=["smoke", "estop", "arm"])
def arm_presses_estops(run: antioch.ScenarioRun) -> None:
    """
    The arm presses every e-stop once with its jaw tips: each button must be
    driven to the bottom of its stroke, spring back when the arm lifts, and
    the housings must not move.
    """

    import numpy as np

    config = load_config()
    simulation, scene, estops, robot = build_estop_scene(config)
    if robot is None:
        raise RuntimeError("config has no robot section")
    presser = EStopPresser(config, robot, loop=False)
    names = estop_names(config)
    travel_mm = config["estop"]["travel_in"] * INCH * 1000.0
    dt = simulation.get_physics_dt()
    render_every = int(config["simulation"]["render_every"])
    antioch.capture_viewport()

    deepest = dict.fromkeys(names, 0.0)
    deepest_other = dict.fromkeys(names, 0.0)
    worst_hover_error = 0.0
    captured: set[str] = set()
    total = presser.cycle_seconds + 1.0
    for index in range(int(round(total / dt))):
        t = index * dt
        label = presser.apply(t)
        step(simulation, scene, render=index % render_every == 0)
        for name, estop in zip(names, estops, strict=True):
            travel = estop_travel_mm(estop)
            if label.endswith(name):
                deepest[name] = min(deepest[name], travel)
            else:
                deepest_other[name] = min(deepest_other[name], travel)
        if label.startswith("hover"):
            goal, _, _ = presser.target(t)
            error = float((presser.tip_position()[0] - presser.robot.data.body_link_pose_w.torch.new_tensor(goal)).norm())
            worst_hover_error = max(worst_hover_error, error)
        if label.startswith("hold") and label not in captured:
            captured.add(label)
            frame = antioch.capture_viewport()
            if frame is not None:
                logger.image(f"camera/{label.replace(' ', '_')}", np.asarray(frame)[:, :, :3])

    run.add_result("worst_hover_tip_error_mm", round(worst_hover_error * 1000.0, 2))
    # The arm's position drives sag a few millimetres under gravity; the hover
    # leaves 25 mm over the head, so within 15 mm still clears it.
    run.check("the tip reached each hover point", worst_hover_error < 0.015, detail=f"worst {worst_hover_error * 1000.0:.1f} mm")
    for entry, estop in zip(config["estops"], estops, strict=True):
        name = entry["name"]
        end = estop_travel_mm(estop)
        base = [float(v) for v in estop.data.root_pos_w.torch[0]]
        drift = math.dist(base, (entry["xy_m"][0], entry["xy_m"][1], config["table"]["size_m"][2]))
        run.add_result(f"{name}_deepest_mm", round(deepest[name], 2))
        run.add_result(f"{name}_end_mm", round(end, 2))
        run.add_result(f"{name}_base_drift_mm", round(drift * 1000.0, 2))
        run.check(f"the arm pressed {name} to the bottom", deepest[name] < -0.97 * travel_mm, detail=f"deepest {deepest[name]:.2f} of -{travel_mm:.2f} mm")
        run.check(f"{name} stayed up while the arm worked elsewhere", deepest_other[name] > -1.0, detail=f"deepest {deepest_other[name]:.2f} mm")
        run.check(f"{name} sprang back after the arm lifted", end > -1.0, detail=f"{end:.2f} mm at the end")
        run.check(f"{name} housing stayed where it was placed", drift < 0.002, detail=f"base drift {drift * 1000.0:.2f} mm")


def main() -> None:
    """
    Build the scene and run the press cycle until the deadline, in real
    time, reporting each press.
    """

    parser = argparse.ArgumentParser(description="Two emergency stops")
    parser.add_argument("--seconds", type=float, default=10.0, help="How long to simulate before exiting")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="Scene configuration YAML")
    parser.add_argument("--write-estop", type=Path, help="Only write the e-stop USD to this path and exit; needs no simulator")
    arguments = parser.parse_args()
    config = load_config(arguments.config)

    if arguments.write_estop:
        print(f"wrote {write_estop_usda(config['estop'], arguments.write_estop)}")
        return

    antioch.start_simulation()
    simulation, scene, estops, robot = build_estop_scene(config)
    presser = EStopPresser(config, robot) if robot is not None else None
    names = estop_names(config)
    dt = simulation.get_physics_dt()
    render_every = int(config["simulation"]["render_every"])

    started = time.monotonic()
    deadline = started + arguments.seconds
    steps = 0
    presses = dict.fromkeys(names, 0)
    deepest = dict.fromkeys(names, 0.0)
    previous = ""
    while time.monotonic() < deadline:
        label = presser.apply(steps * dt) if presser else ""
        step(simulation, scene, render=steps % render_every == 0)
        steps += 1
        for name, estop in zip(names, estops, strict=True):
            deepest[name] = min(deepest[name], estop_travel_mm(estop))
        if label != previous and previous.startswith("hold "):
            name = previous.removeprefix("hold ")
            presses[name] += 1
            print(f"pressed {name} (#{presses[name]}): deepest {deepest[name]:.2f} mm", flush=True)
            deepest[name] = 0.0
        previous = label
        # Keep simulated time from running ahead of the clock, so the stream plays at real speed.
        ahead = started + steps * dt - time.monotonic()
        if ahead > 0:
            time.sleep(ahead)

    for name, estop in zip(estop_names(config), estops, strict=True):
        base = [round(float(v), 4) for v in estop.data.root_pos_w.torch[0]]
        print(f"{name}: base {base}, plunger {estop_travel_mm(estop):.2f} mm")
    print(f"stepped {steps} times over {arguments.seconds:g}s")


if __name__ == "__main__":
    main()
