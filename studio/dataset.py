"""Numbered, crash-readable episodes. The CSV is also the committed frame index."""

import base64
import csv
import json
import os
import time

VIEWS = ("wrist", "side")
JOINTS = [f"j{i}_deg" for i in range(1, 7)] + ["gripper_deg"]
FIELDS = [
    "frame",
    "t_s",
    "encoder_ns",
    *JOINTS,
    "wrist_ns",
    "wrist_seq",
    "side_ns",
    "side_seq",
]
STAGES = (
    "Approach",
    "Grasp",
    "Lift",
    "Carry",
    "Release",
    "Settled",
    "Dropped",
    "Unknown",
)
OUTCOMES = ("Unlabelled", "Success", "Failure", "Partial")


def save_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(pending, path)


class Episodes:
    def __init__(self, root):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.active = self.file = None
        for item in self.list():
            if item["status"] == "Recording":
                folder = self.folder(item["number"])
                with (folder / "encoders.csv").open() as f:
                    rows = list(csv.DictReader(f))
                item.update(
                    status="Interrupted",
                    frames=len(rows),
                    duration=float(rows[-1]["t_s"]) if rows else 0,
                )
                save_json(folder / "episode.json", item)

    def folder(self, number):
        return self.root / f"episode-{int(number):06d}"

    def get(self, number):
        if self.active and self.active["number"] == number:
            return self.active.copy()
        return json.loads((self.folder(number) / "episode.json").read_text())

    def list(self):
        return [
            self.get(int(p.parent.name.split("-")[1]))
            for p in sorted(self.root.glob("episode-*/episode.json"), reverse=True)
        ]

    def next_number(self):
        return 1 + max(
            (
                int(p.name.split("-")[1])
                for p in self.root.glob("episode-*")
                if p.is_dir() and p.name[8:].isdigit()
            ),
            default=0,
        )

    def start(self, dataset, devices):
        if self.active:
            raise ValueError("An episode is already recording")
        number = self.next_number()
        folder = self.folder(number)
        folder.mkdir()
        for view in VIEWS:
            (folder / view).mkdir()
        self.file = (folder / "encoders.csv").open("x", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(FIELDS)
        self.file.flush()
        now = time.monotonic_ns()
        meta = dict(
            number=number,
            dataset=dataset,
            status="Recording",
            frames=0,
            duration=0.0,
            start_ns=now,
            wall_ns=time.time_ns(),
            devices=devices,
            outcome="Unlabelled",
            notes="",
            failure_mode="",
            markers=[],
            gravity_compensation=True,
        )
        save_json(folder / "episode.json", meta)
        self.active = meta
        return number

    def append(self, arm, cameras):
        item = self.active
        i = item["frames"]
        folder = self.folder(item["number"])
        row = [
            i,
            f"{(arm[0] - item['start_ns']) / 1e9:.6f}",
            arm[0],
            *[f"{v:.1f}" for v in arm[1]],
        ]
        for view in VIEWS:
            stamp, seq, image = cameras[view]
            (folder / view / f"{i:06d}.jpg").write_bytes(image)
            row.extend((stamp, seq))
        self.writer.writerow(row)
        self.file.flush()
        item.update(frames=i + 1, duration=float(row[1]))

    def finish(self, reason=None):
        if not self.active:
            return
        item = self.active
        self.file.close()
        item["status"] = "Interrupted" if reason or not item["frames"] else "Saved"
        if reason:
            item["interruption"] = reason
        save_json(self.folder(item["number"]) / "episode.json", item)
        self.active = self.file = None

    def rows(self, number):
        with (self.folder(number) / "encoders.csv").open() as f:
            return list(csv.DictReader(f))

    def label(self, number, data):
        item = self.get(number)
        if item["status"] == "Recording":
            raise ValueError("Finish recording before labelling")
        if data.get("outcome") not in OUTCOMES:
            raise ValueError("Choose an episode outcome")
        updates = {}
        for field, limit in (("dataset", 96), ("notes", 4000), ("failure_mode", 128)):
            value = data.get(field)
            if not isinstance(value, str) or len(value) > limit:
                raise ValueError(f"Invalid {field}")
            updates[field] = value.strip()
        if not updates["dataset"]:
            raise ValueError("Enter a dataset label")
        marks = data.get("markers")
        if not isinstance(marks, list) or len(marks) > item["frames"]:
            raise ValueError("Invalid phase markers")
        seen = set()
        for mark in marks:
            n = mark["frame"]
            if (
                type(n) is not int
                or not 0 <= n < item["frames"]
                or n in seen
                or mark["stage"] not in STAGES
            ):
                raise ValueError(
                    "Each phase marker needs a unique, recorded frame and valid phase"
                )
            seen.add(n)
        item.update(
            updates,
            outcome=data["outcome"],
            markers=sorted(marks, key=lambda m: m["frame"]),
        )
        save_json(self.folder(number) / "episode.json", item)
        return item


def write_mcap(folder, item, out):
    from mcap.writer import Writer, CompressionType

    writer = Writer(out, compression=CompressionType.NONE)
    writer.start()

    def channel(topic, name, props):
        schema = json.dumps(dict(type="object", properties=props)).encode()
        sid = writer.register_schema(name, "jsonschema", schema)
        return writer.register_channel(topic, "json", sid)

    def send(ch, ts, seq, obj):
        writer.add_message(
            ch, ts, json.dumps(obj, separators=(",", ":")).encode(), ts, seq
        )

    joints = channel(
        "/b601/encoders",
        "BotBowl.Encoders",
        {"frame": {"type": "integer"}, **{j: {"type": "number"} for j in JOINTS}},
    )
    images = {
        v: channel(
            "/camera/" + v,
            "foxglove.CompressedImage",
            {
                "timestamp": {
                    "type": "object",
                    "properties": {
                        "sec": {"type": "integer"},
                        "nsec": {"type": "integer"},
                    },
                },
                "frame_id": {"type": "string"},
                "data": {"type": "string", "contentEncoding": "base64"},
                "format": {"type": "string"},
            },
        )
        for v in VIEWS
    }
    stages = channel(
        "/botbowl/stage",
        "BotBowl.Stage",
        {"frame": {"type": "integer"}, "stage": {"type": "string"}},
    )
    marks = {m["frame"]: m for m in item["markers"]}
    writer.add_metadata("episode", {k: json.dumps(v) for k, v in item.items()})
    offset = item["wall_ns"] - item["start_ns"]
    with (folder / "encoders.csv").open() as f:
        for row in csv.DictReader(f):
            n = int(row["frame"])
            timestamp = offset + int(row["encoder_ns"])
            send(
                joints, timestamp, n, {"frame": n, **{j: float(row[j]) for j in JOINTS}}
            )
            if n in marks:
                send(stages, timestamp, n, marks[n])
            for view in VIEWS:
                stamp = offset + int(row[view + "_ns"])
                sec, ns = divmod(stamp, 1_000_000_000)
                data = (folder / view / f"{n:06d}.jpg").read_bytes()
                send(
                    images[view],
                    stamp,
                    int(row[view + "_seq"]),
                    {
                        "timestamp": {"sec": sec, "nsec": ns},
                        "frame_id": view,
                        "format": "jpeg",
                        "data": base64.b64encode(data).decode(),
                    },
                )
    writer.finish()
