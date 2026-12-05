"""Publish saved Quest button corrections as verified, cumulative Antioch dataset versions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import zipfile

from filelock import FileLock

ASSET_NAME = "datasets/b601-quest-button-corrections"
EXPORTER = Path(__file__).with_name("button_dataset.py").resolve()
FORMAT_VERSION = 1


def correction_job(directory, legacy_layouts):
    job = []
    for path in sorted(directory.glob("button-*-frame-*.json")):
        raw = path.read_bytes()
        record = json.loads(raw)
        layout = record.get("layout")
        if layout is None:
            episode = legacy_layouts.get(str(record["episode"]))
            if not episode or episode["target"] != record["target"]:
                raise ValueError(f"{path.name} requires its source recording's layout")
            layout = episode["layout"]
        if record.get("contact_model") != "geometric":
            raise ValueError(f"{path.name} has an unsupported contact model")
        job.append({"path": str(path.resolve()), "layout": layout, "sha256": hashlib.sha256(raw).hexdigest()})
    return job


def publish(directory, legacy_layouts):
    import antioch

    cache = directory / ".antioch-upload"
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(cache / "publisher.lock"):
        job = correction_job(directory, legacy_layouts)
        if not job:
            return
        inputs = [(Path(e["path"]).name, e["sha256"], e["layout"]) for e in job]
        key = hashlib.sha256(json.dumps([FORMAT_VERSION, inputs], sort_keys=True).encode()).hexdigest()
        receipt = cache / f"{key}.receipt.json"
        if receipt.is_file():
            return json.loads(receipt.read_text(encoding="utf-8"))
        archive = cache / f"{key}.zip"
        if not archive.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                work = Path(tmp)
                manifest = work / "job.json"
                manifest.write_text(json.dumps(job), encoding="utf-8")
                dataset = work / "dataset"
                subprocess.run(["uv", "run", "--script", str(EXPORTER), str(manifest), str(dataset)], check=True)
                packed = work / "corrections.zip"
                with zipfile.ZipFile(packed, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as out:
                    for file in sorted(dataset.rglob("*")):
                        if file.is_file() and not any(x.startswith(".") for x in file.relative_to(dataset).parts):
                            out.write(file, file.relative_to(dataset).as_posix())
                packed.replace(archive)
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        version = f"v{FORMAT_VERSION}-{digest[:20]}"
        with antioch.Client() as client:
            result = client.asset.push(archive, name=ASSET_NAME, version=version, content_type="application/zip",
                                       description="Quest-corrected B601 button presses with 15 Hz synthetic wrist and side RGB in LeRobot format.")
            verdict = client.asset.verify(result.asset.asset_id, version=version)
            if not verdict.passed or verdict.actual_sha256 != digest:
                raise RuntimeError(f"Antioch verification failed for {ASSET_NAME} {version}: {verdict}")
        with zipfile.ZipFile(archive) as saved:
            info = json.loads(saved.read("meta/info.json"))
        report = {"asset": ASSET_NAME, "asset_id": result.asset.asset_id, "version": version, "sha256": digest,
                  "episodes": info["total_episodes"], "frames": info["total_frames"], "archive": archive.name}
        pending = receipt.with_suffix(".tmp")
        pending.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        pending.replace(receipt)
        print(f"Verified Antioch dataset {ASSET_NAME} {version} ({report['frames']} frames)", flush=True)
        return report


def watch(directory, layouts, stop, parents=()):
    """Retry durable saves while the editor runs. Keep work off the Quest tracking thread."""
    import psutil

    previous = None
    delay = 5
    while True:
        try:
            signature = sorted((p.name, p.stat().st_mtime_ns) for p in directory.glob("button-*-frame-*.json"))
            if signature != previous:
                publish(directory, layouts)
                previous = signature
            delay = 5
        except Exception as error:
            print(f"Button dataset pending, retrying in {delay}s: {error}", flush=True)
        if stop.is_set() or (parents and not any(psutil.pid_exists(pid) for pid in parents)):
            break
        stop.wait(delay)
        delay = min(120, delay * 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Source data.parquet or compact replay JSON for older saves")
    parser.add_argument("--directory", type=Path, default=Path("datasets/quest/button-corrections"))
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--while-pid", type=int, action="append", default=[])
    args = parser.parse_args()
    source = args.recording if args.recording.suffix == ".json" else args.recording.with_name("episodes.json")
    episodes = json.loads(source.read_text(encoding="utf-8"))
    layouts = {str(e.get("id", e.get("episode_index"))): e for e in episodes}
    if args.watch:
        print(f"Watching {args.directory.resolve()} for Antioch dataset uploads", flush=True)
        watch(args.directory, layouts, threading.Event(), args.while_pid)
    else:
        report = publish(args.directory, layouts)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
