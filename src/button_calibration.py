"""
Ground the button-press digital cousins in the real B601-RS dataset.

    uv run --with huggingface_hub --with pyarrow --with numpy python src/button_calibration.py

Reads the joint columns of thehanazhang/b601-button-press-pi05 (no images),
runs forward kinematics on the arm's URDF and writes
config/button_calibration.json: where the two buttons are relative to the arm
base, the tool orientation at the press, real starting poses, and a few real
joint trajectories for the sim replay check (``button_replay_calibration``).

The joint mapping is identity: dataset J1-J6 in degrees are the URDF's
joint1-joint6 in radians. The evidence is that the 87 press frames, taken
from very different arm postures across six takes, land on two tight
clusters of tcp_tip positions (std 3-7 mm). Left and right follow the
dataset's side-camera convention; projecting both clusters into the URDF's
side_optical_frame puts the +y button on the left in every checked frame.
"""

from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
URDF = PROJECT_ROOT / "assets" / "b601" / "b601.urdf"
OUTPUT = PROJECT_ROOT / "config" / "button_calibration.json"
REPO = "thehanazhang/b601-button-press-pi05"
REVISION = "7d36436053fc48d496fdac2ca55f3c7d2cf1b771"
COLUMNS = ["observation.state", "episode_index", "task_index"]
# Real episodes replayed in sim: two of each side from training, two from the
# held-out take 009, and the one visible miss.
REPLAY_EPISODES = [0, 2, 1, 3, 47, 48, 87]


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    URDF fixed-axis roll, pitch, yaw as a rotation matrix.

    :param roll: About x, radians.
    :param pitch: About y, radians.
    :param yaw: About z, radians.
    :return: 3x3 rotation.
    """

    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def axis_angle(axis: list[float], angle: float) -> np.ndarray:
    """
    Rotation about a unit axis.

    :param axis: The axis.
    :param angle: Radians.
    :return: 3x3 rotation.
    """

    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * k @ k


class Kinematics:
    """
    Forward kinematics over the URDF's joint tree.
    """

    def __init__(self, urdf: Path = URDF) -> None:
        self.joints: dict[str, tuple[str, str, str, np.ndarray, list[float] | None]] = {}
        for joint in ET.parse(urdf).getroot().findall("joint"):
            origin, axis = joint.find("origin"), joint.find("axis")
            transform = np.eye(4)
            if origin is not None:
                transform[:3, :3] = rpy_matrix(*map(float, (origin.get("rpy") or "0 0 0").split()))
                transform[:3, 3] = [float(v) for v in (origin.get("xyz") or "0 0 0").split()]
            child = joint.find("child").get("link")
            self.joints[child] = (joint.find("parent").get("link"), joint.get("name"), joint.get("type"), transform, [float(v) for v in axis.get("xyz").split()] if axis is not None else None)

    def pose(self, state_deg: np.ndarray, link: str) -> np.ndarray:
        """
        A link's pose in the base_link frame.

        :param state_deg: Dataset state: J1-J6 in degrees (the gripper is ignored).
        :param link: URDF link name.
        :return: 4x4 transform.
        """

        q = {f"joint{i + 1}": math.radians(float(state_deg[i])) for i in range(6)}
        chain = []
        while link in self.joints:
            chain.append(self.joints[link])
            link = self.joints[link][0]
        transform = np.eye(4)
        for _, name, kind, origin, axis in reversed(chain):
            motion = np.eye(4)
            if kind == "revolute":
                motion[:3, :3] = axis_angle(axis, q[name])
            transform = transform @ origin @ motion
        return transform


def matrix_to_wxyz(m: np.ndarray) -> list[float]:
    """
    A rotation matrix as a unit quaternion.

    :param m: 3x3 rotation.
    :return: [w, x, y, z].
    """

    w = math.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2.0
    x = math.copysign(math.sqrt(max(0.0, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) / 2.0, m[2, 1] - m[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - m[0, 0] + m[1, 1] - m[2, 2])) / 2.0, m[0, 2] - m[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - m[0, 0] - m[1, 1] + m[2, 2])) / 2.0, m[1, 0] - m[0, 1])
    return [round(v, 6) for v in (w, x, y, z)]


def load_rows(cache: Path | None) -> tuple[dict, dict]:
    """
    The dataset's joint rows and segmentation labels.

    :param cache: Optional local parquet of the joint columns, written on first download.
    :return: Rows grouped by episode (state array, task index) and segmentation by episode.
    """

    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, hf_hub_download

    if cache and cache.exists():
        table = pq.read_table(cache)
    else:
        fs = HfFileSystem()
        base = f"datasets/{REPO}@{REVISION}/data/chunk-000"
        parts = []
        for path in sorted(fs.glob(f"{base}/*.parquet")):
            with fs.open(path) as stream:
                parts.append(pq.read_table(stream, columns=COLUMNS))
        table = pa.concat_tables(parts)
        if cache:
            pq.write_table(table, cache)
    segmentation = json.loads(Path(hf_hub_download(REPO, "meta/segmentation.json", repo_type="dataset", revision=REVISION)).read_text())
    episodes: dict[int, dict] = {}
    for row in table.to_pylist():
        entry = episodes.setdefault(row["episode_index"], {"states": [], "task_index": row["task_index"]})
        entry["states"].append(row["observation.state"])
    return {k: {"states": np.array(v["states"]), "task_index": v["task_index"]} for k, v in episodes.items()}, {e["episode_index"]: e for e in segmentation["episodes"]}


def calibrate(cache: Path | None) -> dict:
    """
    Derive the layout and reference poses from the dataset.

    :param cache: Optional local parquet cache of the joint columns.
    :return: The calibration document.
    """

    kin = Kinematics()
    episodes, segmentation = load_rows(cache)
    press: dict[str, list] = {"left": [], "right": []}
    for index, seg in segmentation.items():
        states = episodes[index]["states"]
        frame = min(seg["visual_evidence_frame"] - seg["source_frame_range"][0], len(states) - 1)
        tip = kin.pose(states[frame], "tcp_tip")[:3, 3]
        if seg["outcome"] != "visible_miss":
            press[seg["target"]].append((index, states[frame], tip))

    buttons = {}
    for side, rows in press.items():
        tips = np.array([r[2] for r in rows])
        centre = tips.mean(axis=0)
        # The medoid press: the real pose whose tip lies closest to the cluster centre.
        medoid = min(rows, key=lambda r: float(np.linalg.norm(r[2] - centre)))
        gripper = kin.pose(medoid[1], "gripper_end")
        buttons[side] = {
            "press_tip_m": [round(float(v), 4) for v in centre],
            "press_tip_std_m": [round(float(v), 4) for v in tips.std(axis=0)],
            "count": len(rows),
            "medoid_episode": int(medoid[0]),
            "medoid_joint_deg": [round(float(v), 2) for v in medoid[1]],
            "medoid_tip_m": [round(float(v), 4) for v in medoid[2]],
            "medoid_gripper_end_m": [round(float(v), 4) for v in gripper[:3, 3]],
            "gripper_end_wxyz": matrix_to_wxyz(gripper[:3, :3]),
        }

    starts = [{"episode": int(i), "target": segmentation[i]["target"], "joint_deg": [round(float(v), 2) for v in e["states"][0]]} for i, e in sorted(episodes.items()) if segmentation[i]["usage"] == "train"]
    replays = [{"episode": i, "target": segmentation[i]["target"], "outcome": segmentation[i]["outcome"], "usage": segmentation[i]["usage"], "joint_deg": [[round(float(v), 2) for v in s] for s in episodes[i]["states"]]} for i in REPLAY_EPISODES]
    miss = episodes[87]["states"]
    miss_tip = min((kin.pose(s, "tcp_tip")[:3, 3] for s in miss), key=lambda p: p[2])
    lengths = [len(e["states"]) for e in episodes.values()]
    return {
        "source": {"repo": REPO, "revision": REVISION, "fps": 15},
        "joint_mapping": "dataset J1-J6 degrees == URDF joint1-joint6 radians (identity)",
        "frame": "arm base_link; +x forward, +y is the button on the left of the side camera image",
        "buttons": buttons,
        "visible_miss_lowest_tip_m": [round(float(v), 4) for v in miss_tip],
        "episode_seconds": {"median": round(float(np.median(lengths)) / 15.0, 2), "min": round(min(lengths) / 15.0, 2), "max": round(max(lengths) / 15.0, 2)},
        "starts": starts,
        "replays": replays,
    }


def main() -> None:
    """
    Write config/button_calibration.json.
    """

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--cache", type=Path, help="Local parquet of the joint columns, reused when present")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    arguments = parser.parse_args()
    document = calibrate(arguments.cache)
    arguments.output.write_text(json.dumps(document, indent=1) + "\n")
    for side, button in document["buttons"].items():
        print(f"{side}: press tip {button['press_tip_m']} m (std {button['press_tip_std_m']}, n={button['count']})")
    print(f"visible miss lowest tip {document['visible_miss_lowest_tip_m']}")
    print(f"wrote {arguments.output}")


if __name__ == "__main__":
    main()
