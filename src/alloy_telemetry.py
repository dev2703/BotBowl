"""
Send button-cousin rollouts and their stats to Alloy Storage.

    uv run python src/alloy_telemetry.py --run RUN_ID             # convert only
    uv run python src/alloy_telemetry.py --run RUN_ID --upload    # and upload

Takes one ``button_failure_cousins`` scenario run (src/button_cousins.py),
downloads its ``data.parquet`` and ``episodes.json`` with the Antioch CLI, and
writes one folder per episode: ``episode.mcap`` and ``metadata.json``. Alloy
makes each folder a mission, and every metadata key becomes a mission filter
(failure mode, takeover reason, corrected, target, shard, ...). A
``run_metadata.json`` beside them holds the run's stats.

MCAP topics, JSON-encoded, one message per recorded frame at 15 Hz:

    /arm/joint_state       j1..j6 and gripper, dataset degrees (the observation)
    /arm/action            the next observed pose (the dataset's action)
    /buttons/plunger       left_mm, right_mm: measured press depth from rest
    /arm/tip               jaw tip in the arm base frame, metres
    /control               source (policy, expert, safety_stop) and phase label
    /camera/side, /camera/wrist   foxglove.CompressedImage JPEG
    /events                failure deviation, takeover, end of episode
    /episode/summary       one message: the episode's labels and measurements

Upload reads ALLOY_API_KEY and ALLOY_DATA_URL from the environment or .env.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONTROL_NAMES = {0: "policy", 1: "expert", 2: "safety_stop", 3: "settle", 4: "teleop"}
JOINTS = ["j1", "j2", "j3", "j4", "j5", "j6", "gripper"]
ALLOY_PREFIX = "botbowl/button-cousins"


def number_schema(fields: list[str], title: str) -> dict[str, Any]:
    """
    JSON schema of a flat message of numbers.

    :param fields: Field names.
    :param title: Schema title.
    :return: The schema.
    """

    return {"title": title, "type": "object", "properties": {name: {"type": "number"} for name in fields}}


SCHEMAS: dict[str, tuple[str, dict[str, Any]]] = {
    "/arm/joint_state": ("b601.JointState", number_schema(JOINTS, "b601.JointState")),
    "/arm/action": ("b601.JointAction", number_schema(JOINTS, "b601.JointAction")),
    "/buttons/plunger": ("b601.Plungers", number_schema(["left_mm", "right_mm"], "b601.Plungers")),
    "/arm/tip": ("b601.TipPosition", number_schema(["x_m", "y_m", "z_m"], "b601.TipPosition")),
    "/control": ("b601.Control", {"title": "b601.Control", "type": "object", "properties": {"source": {"type": "string"}, "phase": {"type": "string"}, "intervention": {"type": "boolean"}}}),
    "/events": ("b601.Event", {"title": "b601.Event", "type": "object", "properties": {"kind": {"type": "string"}, "detail": {"type": "string"}}}),
    "/episode/summary": ("b601.EpisodeSummary", {"title": "b601.EpisodeSummary", "type": "object"}),
}
IMAGE_SCHEMA = {
    "title": "foxglove.CompressedImage",
    "type": "object",
    "properties": {
        "timestamp": {"type": "object", "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}},
        "frame_id": {"type": "string"},
        "data": {"type": "string", "contentEncoding": "base64"},
        "format": {"type": "string"},
    },
}


def load_env() -> None:
    """
    Read KEY=VALUE lines from the project's .env into the environment, keeping set values.
    """

    path = PROJECT_ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.removeprefix("export ").strip(), value.strip().strip('"').strip("'"))


def download_run(run_id: str, folder: Path) -> Path:
    """
    Fetch a scenario run's artifacts with the Antioch CLI.

    :param run_id: Scenario run id.
    :param folder: Where to put them.
    :return: The folder holding data.parquet and episodes.json.
    """

    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(["antioch", "scenario", "download", run_id, "-o", str(folder), "--force"], check=True, capture_output=True)
    if not (folder / "episodes.json").exists():
        raise FileNotFoundError(f"run {run_id} has no episodes.json; is it a button_failure_cousins run that finished?")
    return folder


def shrink_jpeg(data: bytes, width: int) -> bytes:
    """
    Re-encode a JPEG at a smaller width for replay; the dataset keeps the original.

    :param data: JPEG bytes.
    :param width: Target width in pixels, or 0 to keep the original.
    :return: JPEG bytes.
    """

    if not width or not data:
        return data
    from PIL import Image

    image = Image.open(io.BytesIO(data))
    if image.width <= width:
        return data
    image = image.convert("RGB").resize((width, round(image.height * width / image.width)))
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=85)
    return out.getvalue()


def episode_metadata(info: dict[str, Any], run_id: str) -> dict[str, Any]:
    """
    Flat metadata for an episode's mission; every key becomes an Alloy filter.

    :param info: The episode's entry in episodes.json.
    :param run_id: The Antioch scenario run it came from.
    :return: The metadata.
    """

    takeover = info.get("takeover") or {}
    return {
        "Project": "BotBowl",
        "Robot": "B601-RS (sim)",
        "Source": "Antioch digital cousin",
        "Dataset": "thehanazhang/b601-button-press-pi05",
        "Task": info["task"],
        "Target button": info["target"],
        "Failure mode": info["failure_mode"],
        "Failure realised": str(info["failure_realised"]),
        "Takeover reason": takeover.get("reason") or "none",
        "Corrected": str(info["corrected"]),
        "Shard": str(info["shard"]),
        "Episode": str(info["episode_index"]),
        "Start from real episode": str(info["start_from_real_episode"]),
        "Antioch run": run_id,
    }


def write_episode_mcap(path: Path, rows: list[dict[str, Any]], info: dict[str, Any], start_ns: int, fps: int, image_width: int) -> int:
    """
    Write one episode as MCAP.

    :param path: Output file.
    :param rows: The episode's dataset rows in frame order.
    :param info: The episode's labels.
    :param start_ns: Log time of the first frame.
    :param fps: Recording rate.
    :param image_width: Width to re-encode camera frames at, 0 for the original.
    :return: Messages written.
    """

    from mcap.writer import Writer

    phase_starts = sorted((first, label) for label, first in info.get("phases", []))

    def phase_at(frame: int) -> str:
        current = ""
        for first, label in phase_starts:
            if first <= frame:
                current = label
        return current

    count = 0
    with path.open("wb") as stream:
        writer = Writer(stream)
        writer.start(profile="", library="botbowl-alloy-telemetry")
        channels = {}
        for topic, (name, schema) in SCHEMAS.items():
            schema_id = writer.register_schema(name=name, encoding="jsonschema", data=json.dumps(schema).encode())
            channels[topic] = writer.register_channel(topic=topic, message_encoding="json", schema_id=schema_id)
        image_schema = writer.register_schema(name="foxglove.CompressedImage", encoding="jsonschema", data=json.dumps(IMAGE_SCHEMA).encode())
        for camera in ("side", "wrist"):
            channels[f"/camera/{camera}"] = writer.register_channel(topic=f"/camera/{camera}", message_encoding="json", schema_id=image_schema)

        def emit(topic: str, t_ns: int, message: dict[str, Any]) -> None:
            nonlocal count
            writer.add_message(channel_id=channels[topic], log_time=t_ns, publish_time=t_ns, data=json.dumps(message).encode(), sequence=count)
            count += 1

        takeover = info.get("takeover") or {}
        for row in rows:
            k = int(row["frame_index"])
            t_ns = start_ns + round(k * 1e9 / fps)
            emit("/arm/joint_state", t_ns, dict(zip(JOINTS, row["observation.state"], strict=True)))
            emit("/arm/action", t_ns, dict(zip(JOINTS, row["action"], strict=True)))
            emit("/buttons/plunger", t_ns, {"left_mm": row["sim.plunger_mm"][0], "right_mm": row["sim.plunger_mm"][1]})
            emit("/arm/tip", t_ns, dict(zip(["x_m", "y_m", "z_m"], row["sim.tip_pos_m"], strict=True)))
            source = CONTROL_NAMES.get(int(row["sim.control_source"]), "unknown")
            emit("/control", t_ns, {"source": source, "phase": phase_at(k), "intervention": source != "policy"})
            for camera in ("side", "wrist"):
                data = (row.get(f"observation.images.{camera}") or {}).get("bytes")
                if data:
                    emit(f"/camera/{camera}", t_ns, {"timestamp": {"sec": t_ns // 1_000_000_000, "nsec": t_ns % 1_000_000_000}, "frame_id": f"{camera}_optical_frame", "data": base64.b64encode(shrink_jpeg(data, image_width)).decode(), "format": "jpeg"})
            if info.get("first_deviation_frame") == k:
                emit("/events", t_ns, {"kind": "first_deviation", "detail": f"tip strays from the nominal press plan ({info['failure_mode']})"})
            if takeover.get("frame") == k:
                emit("/events", t_ns, {"kind": "takeover", "detail": f"{takeover['reason']}: supervisor hands control to the {'safe stop' if takeover['reason'] == 'feedback_timeout' else 'expert'}"})
        end_ns = start_ns + round(len(rows) * 1e9 / fps)
        emit("/events", end_ns, {"kind": "episode_end", "detail": f"corrected={info['corrected']}"})
        emit("/episode/summary", end_ns, info)
        writer.finish()
    return count


def convert(folder: Path, out: Path, run_id: str, image_width: int) -> dict[str, Any]:
    """
    Write every episode's mission folder and the run's stats.

    :param folder: Holds data.parquet and episodes.json.
    :param out: Output folder, one subfolder per episode.
    :param run_id: Scenario run id, recorded in the metadata.
    :param image_width: Camera re-encode width, 0 to keep the original.
    :return: The run stats.
    """

    import pyarrow.parquet as pq

    infos = json.loads((folder / "episodes.json").read_text())
    table = pq.read_table(folder / "data.parquet")
    by_episode: dict[int, list[dict[str, Any]]] = {}
    for row in table.to_pylist():
        by_episode.setdefault(int(row["episode_index"]), []).append(row)
    out.mkdir(parents=True, exist_ok=True)
    start_ns = time.time_ns()
    messages = 0
    for info in infos:
        rows = sorted(by_episode[info["episode_index"]], key=lambda r: r["frame_index"])
        episode_dir = out / f"ep{info['episode_index']:04d}_{info['failure_mode']}"
        episode_dir.mkdir(exist_ok=True)
        # Space episodes a minute apart so their missions do not overlap in time.
        messages += write_episode_mcap(episode_dir / "episode.mcap", rows, info, start_ns + info["episode_index"] * 60_000_000_000, 15, image_width)
        (episode_dir / "metadata.json").write_text(json.dumps(episode_metadata(info, run_id), indent=1))

    realised = [i for i in infos if i["failure_realised"]]
    trainable = [i for i in realised if i["failure_mode"] != "j4_feedback_loss"]
    stats = {
        "Project": "BotBowl",
        "Antioch run": run_id,
        "episodes": len(infos),
        "frames": sum(i["length"] for i in infos),
        "failures_realised": len(realised),
        "corrected": sum(bool(i["corrected"]) for i in realised),
        "correction_rate_excluding_safe_stops": round(sum(bool(i["corrected"]) for i in trainable) / len(trainable), 3) if trainable else None,
        "by_failure_mode": {mode: {"episodes": n, "realised": sum(i["failure_realised"] for i in infos if i["failure_mode"] == mode), "corrected": sum(bool(i["corrected"]) for i in infos if i["failure_mode"] == mode)} for mode, n in Counter(i["failure_mode"] for i in infos).items()},
        "takeover_reasons": dict(Counter((i["takeover"] or {}).get("reason") or "none" for i in infos)),
        "mean_takeover_frame": round(sum(i["takeover"]["frame"] for i in realised if i["takeover"].get("frame") is not None) / max(1, len(realised)), 1),
        "note": "Scripted failure injections seeded from Alloy's ranking of the button dataset, not pi0.5 rollouts; plunger depth is simulated.",
    }
    (out / "run_metadata.json").write_text(json.dumps(stats, indent=1))
    stats["mcap_messages"] = messages
    stats["output"] = str(out)
    return stats


def upload(out: Path, run_id: str) -> str:
    """
    Upload the converted folder to Alloy Storage.

    :param out: The converted folder.
    :param run_id: Scenario run id, used in the Storage path.
    :return: The Storage prefix written.
    """

    from alloy import storage

    load_env()
    with storage.connect() as store:
        result = store.upload_folder(str(out), path=f"{ALLOY_PREFIX}/{run_id}", overwrite=False)
    return result.prefix


def main() -> None:
    """
    Convert one run, and upload it when asked.
    """

    parser = argparse.ArgumentParser(description="Send button-cousin rollouts and stats to Alloy")
    parser.add_argument("--run", required=True, help="button_failure_cousins scenario run id")
    parser.add_argument("--artifacts", type=Path, help="Folder already holding the run's data.parquet and episodes.json")
    parser.add_argument("--out", type=Path, help="Output folder (default outputs/alloy/RUN)")
    parser.add_argument("--image-width", type=int, default=640, help="Re-encode camera frames at this width for replay; 0 keeps 1280")
    parser.add_argument("--upload", action="store_true", help="Upload to Alloy Storage")
    arguments = parser.parse_args()

    artifacts = arguments.artifacts or download_run(arguments.run, PROJECT_ROOT / "outputs" / "runs" / arguments.run)
    out = arguments.out or PROJECT_ROOT / "outputs" / "alloy" / arguments.run
    stats = convert(artifacts, out, arguments.run, arguments.image_width)
    print(json.dumps(stats, indent=1))
    if arguments.upload:
        print(f"uploaded to {upload(out, arguments.run)}")


if __name__ == "__main__":
    main()
