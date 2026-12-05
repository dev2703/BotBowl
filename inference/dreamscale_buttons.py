# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["dreamscale==0.1.0a399", "numpy", "Pillow"]
# ///
"""Request absolute B601-RS joint targets from the Dreamscale button policy."""

import argparse
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import csv
import json
import sys
import time
from pathlib import Path

import dreamscale
import httpx
import dreamscale.robot
import numpy as np
from PIL import Image

DEFAULT_DEPLOYMENT = "clove-robotics/b601-button-pi05-step-3000-2"
MODEL_REPO = "thehanazhang/b601-button-pi05-step-3000"
MODEL_REVISION = "c64fb03703a0a84153c64ce496d6e4d9a8512949"

CONTACT_SLUG = "clove-robotics/b601-button-pi05-contact-v1"
CONTACT_REPO = "thehanazhang/b601-button-pi05-contact-v1"
CONTACT_REVISION = "ac422e07b0b7c3d625686468b228de441eefa906"

BASELINE_SLUG = "clove-robotics/b601-button-pi05-baseline"
BASELINE_REPO = "thehanazhang/b601-button-pi05-baseline"
BASELINE_REVISION = "080b3c2bd8ab70f27e0df056e77df5ef90f49a0e"


def resolve_deployment(requested: str | None = None) -> dict:
    """Find the ready deployment built from these exact HF weights."""
    from dreamscale.checkpoints_cmd import run_list

    for attempt in range(3):
        try:
            rows = run_list(model="pi0.5", json_output=True, print_fn=lambda _: None)["checkpoints"]
            break
        except (httpx.NetworkError, httpx.TimeoutException) as exc:
            if attempt == 2:
                raise RuntimeError(f"Dreamscale deployment lookup failed after 3 attempts "
                                   f"({type(exc).__name__}). Check connectivity and retry.") from None
            delay = 2 ** attempt
            print(f"Dreamscale deployment lookup interrupted. Retrying in {delay}s.", file=sys.stderr)
            time.sleep(delay)
    if requested is None:
        requested = DEFAULT_DEPLOYMENT
    baseline_only = requested == "baseline"
    if baseline_only:
        requested = BASELINE_SLUG
    matches = []
    for row in rows:
        if row.get("status") != "ready":
            continue
        if requested not in (row.get("full_slug"), row.get("id")):
            continue
        source = row.get("source") or {}
        weights = (source.get("repo"), source.get("resolved_revision") or source.get("revision"))
        if row.get("full_slug") == CONTACT_SLUG:
            if weights == (CONTACT_REPO, CONTACT_REVISION):
                matches.append(row)
            continue
        baseline = (row.get("full_slug") == BASELINE_SLUG
                    and weights == (BASELINE_REPO, BASELINE_REVISION))
        if baseline or (not baseline_only and weights == (MODEL_REPO, MODEL_REVISION)):
            matches.append(row)
    if not matches:
        raise RuntimeError(f"No ready deployment with the expected checkpoint for {requested}.")
    if len(matches) > 1:
        raise RuntimeError(f"Multiple ready deployments match {requested}. Select one by ID.")
    return matches[0]

JOINT_COLUMNS = ("j1_deg", "j2_deg", "j3_deg", "j4_deg", "j5_deg", "j6_deg", "gripper_deg")
PROMPTS = {"left": "Press the left red button.", "right": "Press the right red button."}


class ButtonPolicy:
    def __init__(self, session, gripper_hold_deg: float | None = None):
        if gripper_hold_deg is not None and not np.isfinite(gripper_hold_deg):
            raise ValueError("Gripper hold angle must be finite")
        self._gripper_hold_deg = gripper_hold_deg
        self._session = session
        contract = session.contract
        self.chunk_size = getattr(contract, "chunk_size", None)
        self._views = [(key, key.removeprefix("observation.images.")) for key in contract.camera_keys]
        if sorted(view for _, view in self._views) != ["side", "wrist"]:
            raise ValueError(f"Unexpected B601 camera keys: {contract.camera_keys}")
        if (contract.state_dim, contract.action_dim, contract.action_hz) != (7, 7, 15):
            raise ValueError(f"Expected 7 state values and 7 action values at 15 Hz, got {contract}")

    def predict(self, *, wrist_rgb: np.ndarray, side_rgb: np.ndarray,
                state_deg: Sequence[float], button: str,
                capture_time_ns: int | None = None, allow_missing_axes: bool = False) -> np.ndarray:
        """Return an (N, 7) chunk in degrees, ordered J1–J6, gripper.

        J7 is pinned on every row to the explicit hold or the first measured J7 of this session.
        Supply synchronized HWC uint8 RGB images and the corresponding measured pose.
        For live samples, capture_time_ns is an optional Unix-epoch timestamp.
        """
        if button not in PROMPTS:
            raise ValueError("button must be 'left' or 'right'")
        state = np.asarray(state_deg, dtype=float)
        if state.shape != (7,) or not np.isfinite(state).all():
            raise ValueError("state_deg must contain seven finite joint angles")
        if self._gripper_hold_deg is None:
            self._gripper_hold_deg = float(state[6])
        frames = {"wrist": wrist_rgb, "side": side_rgb}
        observation = dreamscale.robot.observation(
            cameras={key: frames[view] for key, view in self._views},
            state=state.tolist(),
            capture_time_ns=capture_time_ns,
        )
        result = self._session.predict(observation, instruction=PROMPTS[button], timeout_s=60)
        chunk = np.asarray(result.actions, dtype=np.float32)
        if (chunk.ndim != 2 or chunk.shape[0] == 0 or chunk.shape[1] != 7
                or (not allow_missing_axes and not np.isfinite(chunk).all())):
            raise ValueError(f"Dreamscale returned an invalid B601 action chunk with shape {chunk.shape}")
        actions = chunk.copy()
        actions[:, 6] = self._gripper_hold_deg
        return actions


@contextmanager
def connect(deployment: str | None = None, *, gripper_hold_deg: float | None = None) -> Iterator[ButtonPolicy]:
    """Keep one Dreamscale session open across predictions and close it on exit."""
    ready = resolve_deployment(deployment)
    with dreamscale.connect("pi0.5", deployment=ready["id"], keep_warm=0) as session:
        policy = ButtonPolicy(session, gripper_hold_deg)
        policy.model_revision = ready["source"].get("resolved_revision") or ready["source"]["revision"]
        yield policy


def read_studio_frame(take: Path, index: int):
    with (take / "encoders.csv").open(newline="") as stream:
        row = next((r for r in csv.DictReader(stream) if int(r["frame"]) == index), None)
    if row is None:
        raise ValueError(f"Frame {index} is absent from {take}/encoders.csv")
    images = {}
    for view in ("wrist", "side"):
        with Image.open(take / view / f"{index:06d}.jpg") as image:
            images[view + "_rgb"] = np.asarray(image.convert("RGB"))
    return {**images, "state_deg": [float(row[name]) for name in JOINT_COLUMNS]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--take", required=True, type=Path, help="Studio episode directory")
    parser.add_argument("--frame", required=True, type=int, help="Source frame number")
    parser.add_argument("--button", required=True, choices=PROMPTS)
    parser.add_argument("--deployment", help="Use baseline for the original 1,000-step model, or specify a ready deployment slug")
    args = parser.parse_args()
    sample = read_studio_frame(args.take, args.frame)
    with connect(args.deployment) as policy:
        actions = policy.predict(**sample, button=args.button)
    print(json.dumps({"model_revision": policy.model_revision, "button": args.button, "hz": 15,
                      "columns": JOINT_COLUMNS, "actions_deg": actions.tolist()}))
