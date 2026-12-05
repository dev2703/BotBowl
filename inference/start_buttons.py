# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["dreamscale==0.1.0a399", "numpy", "Pillow"]
# ///
"""Approach the button start with J7 pinned, then preview or execute the button policy."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def predict(directory, button, deployment):
    from dreamscale_buttons import connect
    import numpy as np
    from PIL import Image

    with open(directory / "state.json") as stream:
        snapshot = json.load(stream)
    q = snapshot["measured_deg"]
    frames = {}
    for view in ("wrist", "side"):
        with Image.open(directory / (view + ".jpg")) as image:
            frames[view + "_rgb"] = np.asarray(image.convert("RGB"))
    with connect(deployment, gripper_hold_deg=snapshot["gripper_hold_deg"]) as policy:
        actions = policy.predict(**frames, state_deg=q, button=button)
    print(json.dumps({"button": button, "gripper_hold_deg": round(snapshot["gripper_hold_deg"]),
                      "state_deg": list(map(round, q)),
                      "actions_deg": np.rint(actions).astype(int).tolist()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--button", choices=("left", "right"))
    parser.add_argument("--deployment", help="Use baseline for the original 1,000-step model, or specify a ready deployment slug")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Inspect the rig without enabling motors")
    mode.add_argument("--position-only", action="store_true", help="Approach and hold without cloud inference")
    mode.add_argument("--execute", action="store_true", help="Execute one closed-loop button attempt")
    mode.add_argument("--continuous", action="store_true", help="Execute successive policy chunks until stopped")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--pin", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--snapshot", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        from button_rollout import serve
        serve(args.worker, args.button, args.deployment, args.pin)
        return
    if args.snapshot:
        predict(args.snapshot, args.button, args.deployment)
        return
    if not args.check and not sys.stdin.isatty():
        parser.error("Run the powered approach in an interactive terminal to retain stop and release control.")
    if not args.button and not (args.check or args.position_only):
        args.button = input("Target button (left/right, as seen in the side view): ").strip().lower()
        if args.button not in ("left", "right"):
            parser.error("Choose left or right.")

    deployment = None
    if not (args.check or args.position_only):
        from dreamscale_buttons import resolve_deployment
        ready = resolve_deployment(args.deployment)
        deployment = "baseline" if args.deployment == "baseline" else ready["id"]
        print(f"Using {ready['full_slug']} ({ready['source']['repo']}).", flush=True)

    clove = Path(os.environ.get("BOTBOWL_CLOVE", Path.home() / "clove-robotics")).resolve()
    runtime = clove / "output/strawberry-direct-mac-20261026"
    python = clove / "robot-source/.venv/bin/python"
    build = REPO / "build/studio"
    build.mkdir(parents=True, exist_ok=True)
    source = REPO / "studio/camera.swift"
    camera = build / "camera"
    if not camera.exists() or camera.stat().st_mtime < source.stat().st_mtime:
        # Atomic publication also works when two launchers start together.
        with tempfile.TemporaryDirectory(dir=build) as tmp:
            binary = Path(tmp) / "camera"
            subprocess.run(["swiftc", "-O", "-module-cache-path", str(build / "module-cache"),
                            str(source), "-o", str(binary)], check=True)
            binary.replace(camera)
    library = os.environ.get("CLOVE_REAL_PCBUSB", str(Path.home() / "lib/libPCBUSB.0.13.dylib"))
    for path in (python, runtime / "tap/libPCBUSB.dylib", Path(library)):
        if not path.is_file():
            raise RuntimeError(f"Missing Mac rig dependency: {path}")
    env = dict(os.environ, BOTBOWL_CLOVE=str(clove), CLOVE_REAL_PCBUSB=library,
               DYLD_LIBRARY_PATH=str(runtime / "tap"),
               PYTHONPATH=os.pathsep.join(map(str, [clove, clove / "jetson/src",
                                                     clove / "robot-source/reBotArm_control_py"])))
    # The owner runs on the rig SDK interpreter. Predictions use the original
    # uv environment, in a separate process that has no motor handles.
    argv = [str(python), "-u", str(HERE / "button_approach.py"), sys.executable,
            "check" if args.check else "hold" if args.position_only else args.button]
    if deployment:
        argv.append(deployment)
    if args.execute:
        argv.append("--execute")
    elif args.continuous:
        argv.append("--continuous")
    os.execve(python, argv, env)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as exc:
        sys.exit(str(exc))
