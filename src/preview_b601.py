"""Load the BotBowl arm and its two camera views in an Antioch Isaac Lab session."""
import argparse
from pathlib import Path

import antioch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", choices=["arm", "wrist", "side"], default="arm")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--usd", type=Path, default=Path(__file__).resolve().parents[1] / "assets/b601/b601.usdc")
    args = parser.parse_args()
    if args.steps < 1 or not args.usd.is_file():
        parser.error("Supply a positive step count and an existing robot USD.")

    antioch.start_simulation()
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab_physx.physics import PhysxCfg
    from isaacsim.core.utils.viewports import set_camera_view
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import UsdGeom, UsdLux

    sim = SimulationContext(SimulationCfg(dt=1 / 120, physics=PhysxCfg()))
    stage = antioch.stage()
    robot = UsdGeom.Xform.Define(stage, "/World/B601")
    robot.GetPrim().GetReferences().AddReference(str(args.usd.resolve()))
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(900)
    cameras = {prim.GetParent().GetName(): prim.GetPath() for prim in stage.Traverse() if prim.IsA(UsdGeom.Camera)}
    for frame in ("wrist_optical_frame", "side_optical_frame"):
        print(f"{frame}: {cameras[frame]}")
    sim.reset()
    if args.view == "arm":
        set_camera_view(eye=[0.9, -1.1, 0.7], target=[0.16, 0, 0.20], camera_prim_path="/OmniverseKit_Persp")
    else:
        viewport = get_active_viewport()
        if viewport is None:
            raise RuntimeError("Use --stream to display an onboard camera.")
        viewport.camera_path = cameras[args.view + "_optical_frame"]
    for _ in range(args.steps):
        sim.step(render=True)


if __name__ == "__main__":
    main()
