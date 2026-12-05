"""Publish saved Quest button corrections as verified, cumulative Antioch dataset versions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

from filelock import FileLock

ASSET_NAME = "datasets/b601-quest-button-corrections"
EXPORTER = Path(__file__).with_name("button_dataset.py").resolve()
FORMAT_VERSION = 1


def correction_job(paths, legacy_layouts):
    job = []
    for path in sorted(paths):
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


def selected_job(directory, cache, selected, layouts):
    # An explicit upload adds one correction to this workstation's verified dataset.
    # Old receipts predate the inputs field, but their ZIP contains the same lineage.
    previous = {}
    for path in cache.glob("*.receipt.json"):
        receipt = json.loads(path.read_text(encoding="utf-8"))
        inputs = receipt.get("inputs")
        if inputs is None:
            with zipfile.ZipFile(cache / receipt["archive"]) as archive:
                episodes = json.loads(archive.read("corrections/manifest.json"))["episodes"]
            inputs = [(e["raw"], e["sha256"], e["layout"]) for e in episodes]
        for name, digest, layout in inputs:
            previous[name] = {"path": str((directory / name).resolve()), "sha256": digest, "layout": layout}
    if selected.parent.resolve() != directory.resolve() or not selected.match("button-*-frame-*.json"):
        raise ValueError("Choose a saved correction in the output directory.")
    entry, = correction_job([selected], layouts)
    if selected.name in previous and previous[selected.name] != entry:
        raise ValueError(f"{selected.name} differs from its verified version")
    previous[selected.name] = entry
    return [previous[name] for name in sorted(previous)]


def publish(directory, legacy_layouts, *, selected=None):
    import antioch

    cache = directory / ".antioch-upload"
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(cache / "publisher.lock"):
        if selected is None:
            job = correction_job(directory.glob("button-*-frame-*.json"), legacy_layouts)
        else:
            job = selected_job(directory, cache, selected, legacy_layouts)
        if not job:
            return
        inputs = [[Path(e["path"]).name, e["sha256"], e["layout"]] for e in job]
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
                  "episodes": info["total_episodes"], "frames": info["total_frames"], "archive": archive.name,
                  "inputs": inputs}
        pending = receipt.with_suffix(".tmp")
        pending.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        pending.replace(receipt)
        print(f"Verified Antioch dataset {ASSET_NAME} {version} ({report['frames']} frames)", flush=True)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Source data.parquet or compact replay JSON for older saves")
    parser.add_argument("--directory", type=Path, default=Path("datasets/quest/button-corrections"))
    parser.add_argument("--correction", help="Publish only this saved filename and previously verified corrections")
    args = parser.parse_args()
    source = args.recording if args.recording.suffix == ".json" else args.recording.with_name("episodes.json")
    episodes = json.loads(source.read_text(encoding="utf-8"))
    layouts = {str(e.get("id", e.get("episode_index"))): e for e in episodes}
    selected = args.directory / args.correction if args.correction else None
    report = publish(args.directory, layouts, selected=selected)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
