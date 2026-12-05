"""Replay a recorded ReBot button attempt and take over in the Quest.

The recording supplies the joint poses and button travel. Live takeovers use
URDF kinematics and geometric button contact. This does not restore hidden
PhysX state from the source run.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import time
from typing import Any
from uuid import uuid4
import xml.etree.ElementTree as ET

import numpy as np

from quest_math import ClutchMapper, mat_to_quat, rot_y, rot_z, view_yaw
from quest_server import QuestServer
from scene_export import Part, box_mesh, cylinder_mesh, merge_parts, pack_scene


ROBOT = Path(__file__).resolve().parents[2] / "assets" / "b601" / "b601.urdf"
ARM_JOINTS = tuple(f"joint{number}" for number in range(1, 7))
TIP_OFFSET = np.array([0.0302, 0.0, 0.0])
BUTTONS = ("left", "right")
VIEW = {"eye": [0.72, 0.48, 0.78], "target": [0.35, 0.0, 0.11], "floor_z": -0.76}
STEP_HZ = 30


def parse_vector(text: str) -> np.ndarray:
    return np.fromstring(text, dtype=float, sep=" ")


def axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    cross = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)


def origin(element: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    frame = element.find("origin")
    if frame is None:
        return np.zeros(3), np.eye(3)
    roll, pitch, yaw = parse_vector(frame.get("rpy", "0 0 0"))
    return parse_vector(frame.get("xyz", "0 0 0")), rot_z(yaw) @ rot_y(pitch) @ axis_rotation(np.array((1, 0, 0)), roll)


def stl_triangles(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if len(raw) >= 84:
        count = struct.unpack_from("<I", raw, 80)[0]
        if len(raw) == 84 + count * 50:
            record = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
            return np.frombuffer(raw, dtype=record, offset=84)["vertices"].reshape(-1, 3)
    return np.array([parse_vector(line.strip()[7:]) for line in raw.decode("ascii").splitlines()
                     if line.strip().startswith("vertex ")], dtype=np.float32)


@dataclass
class Joint:
    name: str
    child: str
    kind: str
    xyz: np.ndarray
    rotation: np.ndarray
    axis: np.ndarray


class ReBot:
    def __init__(self, urdf: Path):
        robot = ET.parse(urdf).getroot()
        self.children: dict[str, list[Joint]] = defaultdict(list)
        self.limits = np.zeros((6, 2))
        for node in robot.findall("joint"):
            name = node.attrib["name"]
            xyz, rotation = origin(node)
            axis_element = node.find("axis")
            axis = parse_vector(axis_element.attrib["xyz"]) if axis_element is not None else np.zeros(3)
            joint = Joint(name, node.find("child").attrib["link"], node.attrib["type"], xyz, rotation, axis)
            self.children[node.find("parent").attrib["link"]].append(joint)
            if name in ARM_JOINTS:
                limit = node.find("limit")
                self.limits[ARM_JOINTS.index(name)] = float(limit.attrib["lower"]), float(limit.attrib["upper"])
        colors = {node.attrib["name"]: tuple(parse_vector(node.find("color").attrib["rgba"])[:3])
                  for node in robot.findall("material")}
        self.links = [node.attrib["name"] for node in robot.findall("link")]
        self.parts = []
        for index, link in enumerate(robot.findall("link")):
            for visual in link.findall("visual"):
                mesh = visual.find("geometry/mesh")
                if mesh is None:
                    continue
                points = stl_triangles(urdf.parent / mesh.attrib["filename"])
                xyz, rotation = origin(visual)
                scale = parse_vector(mesh.get("scale", "1 1 1"))
                material = visual.find("material")
                color = colors.get(material.get("name") if material is not None else None, (0.5, 0.51, 0.53))
                self.parts.append(Part(index, color, (points * scale) @ rotation.T + xyz, np.arange(len(points))))

    def pose(self, angles: np.ndarray, jaw: float):
        frames = {"base_link": (np.zeros(3), np.eye(3))}
        pivots = np.empty((6, 3))
        axes = np.empty((6, 3))

        def visit(parent: str):
            p, r = frames[parent]
            for joint in self.children[parent]:
                xyz = p + r @ joint.xyz
                rotation = r @ joint.rotation
                if joint.name in ARM_JOINTS:
                    index = ARM_JOINTS.index(joint.name)
                    pivots[index] = xyz
                    axes[index] = rotation @ joint.axis
                    rotation = rotation @ axis_rotation(joint.axis, angles[index])
                elif joint.kind == "prismatic":
                    xyz = xyz + rotation @ joint.axis * jaw
                frames[joint.child] = xyz, rotation
                visit(joint.child)

        visit("base_link")
        p, rotation = frames["gripper_end"]
        tip = p + rotation @ TIP_OFFSET
        jacobian = np.vstack((np.cross(axes, tip - pivots).T, axes.T))
        return frames, tip, rotation, jacobian


def load_recording(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    import pyarrow.parquet as parquet

    episodes = json.loads(path.with_name("episodes.json").read_text(encoding="utf-8"))
    by_id: dict[int, list] = defaultdict(list)
    columns = ["episode_index", "frame_index", "timestamp", "observation.state", "sim.plunger_mm", "sim.tip_pos_m"]
    for batch in parquet.ParquetFile(path).iter_batches(columns=columns):
        for row in batch.to_pylist():
            by_id[row["episode_index"]].append([row[name] for name in columns[1:]])
    result = []
    for metadata in episodes:
        frames = sorted(by_id[metadata["episode_index"]])
        if not frames or [frame[0] for frame in frames] != list(range(len(frames))):
            raise ValueError(f"Episode {metadata['episode_index']} has missing or duplicate frames.")
        result.append({"id": str(metadata["episode_index"]), "target": metadata["target"],
                       "reason": metadata["failure_mode"].replace("_", " "), "layout": metadata["layout"],
                       "takeover": metadata["takeover"]["frame"], "frames": frames})
    return result


def colored_part(body: int, color: tuple, mesh: tuple, xyz: tuple) -> Part:
    points, triangles = mesh
    return Part(body, color, points + xyz, triangles.reshape(-1))


def button_scene_parts(robot, layout):
    parts = robot.parts + [colored_part(-1, (0.31, 0.24, 0.17), box_mesh((0.48, 0.34, 0.02)), (0.32, 0, -0.02))]
    housing = layout["housing_height_in"] * 0.0254
    radius = layout["head_diameter_mm"] / 2000
    for index, name in enumerate(BUTTONS):
        x, y = layout["centres_m"][name]
        parts.append(colored_part(-1, (0.76, 0.64, 0.24), box_mesh((0.029, 0.027, housing / 2)), (x, y, housing / 2)))
        parts.append(colored_part(len(robot.links) + index, (0.8, 0.07, 0.04), cylinder_mesh(radius, 0.012), (0, 0, -0.006)))
    return merge_parts(parts)


def controller_pose(pose: Any):
    if not isinstance(pose, dict):
        return None, None
    position, rotation = np.asarray(pose.get("pos"), dtype=float), np.asarray(pose.get("quat"), dtype=float)
    if position.shape != (3,) or rotation.shape != (4,) or not np.isfinite(position).all() or not np.isfinite(rotation).all():
        return None, None
    return position, rotation


class ButtonReplay:
    def __init__(self, server: QuestServer, robot: ReBot, episodes: list[dict], output: Path, *, local_only: bool = False):
        self.server = server
        self.robot = robot
        self.episodes = {episode["id"]: episode for episode in episodes}
        self.output = output
        self.local_only = local_only
        self.uploader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="button-upload")
        self.upload_future = None
        self.scene_id = int(time.time()) & 0x7FFFFFFF
        self.mapper = ClutchMapper(motion_scale=0.7, camera_yaw=view_yaw(VIEW["eye"], VIEW["target"]), max_pos_step=0.012)
        self.mode = "idle"
        self.running = False
        self.event = None
        self.error = None
        self.saved = 0
        self.note = "Reconstructed button contact"
        self.previous_a = self.previous_b = False
        self.recorded: list[dict] = []
        self.open("1000" if "1000" in self.episodes else next(iter(self.episodes)))

    def open(self, episode_id: str):
        self.episode = self.episodes[episode_id]
        self.layout = self.episode["layout"]
        self.centers = np.array([self.layout["centres_m"][side] for side in BUTTONS])
        self.radius = self.layout["head_diameter_mm"] / 2000
        self.travel = self.layout["travel_mm"] / 1000
        self.head_z = self.layout["head_top_m"]
        body_names = self.robot.links + list(BUTTONS)
        self.scene_id += 1
        self.server.set_scene(pack_scene(body_names, button_scene_parts(self.robot, self.layout), VIEW, self.scene_id))
        self.review = uuid4().hex
        self.mode = "review"
        self.error = None
        self.note = f"Target {self.episode['target']} button · reconstructed contact"
        self.running = False
        self.recorded = []
        self.seek(self.episode["takeover"])

    def seek(self, frame: int):
        if not 0 <= frame < len(self.episode["frames"]):
            raise ValueError("Choose a recorded frame on the timeline.")
        self.frame = frame
        _, _, angles, plunger, _ = self.episode["frames"][frame]
        self.angles = np.deg2rad(angles[:6])
        self.jaw = float(np.clip(angles[6] / 32, 0, 1) * 0.0085)
        self.plunger = np.array(plunger) / 1000
        self.mapper.reset()

    def commands(self, tracked: bool):
        if self.upload_future is not None and self.upload_future.done():
            try:
                receipt = self.upload_future.result()
                self.upload_state = "verified"
                self.note = f"Verified on Antioch · {receipt['version']}"
            except Exception as error:
                self.upload_state = "failed"
                self.note = f"Upload failed · {error}"
            self.upload_future = None
        for request in self.server.recovery_commands():
            command = request["command"]
            try:
                if self.upload_future is not None:
                    continue
                if command == "open" and not self.running and self.mode != "correction":
                    self.open(request["episode"])
                elif self.mode == "saved" and request.get("review") == self.review:
                    if command == "upload" and not self.local_only and self.upload_state != "verified":
                        from button_upload import publish
                        self.upload_future = self.uploader.submit(publish, self.output, self.episodes, selected=self.saved_file)
                        self.upload_state = "uploading"
                        self.note = "Preparing and uploading to Antioch…"
                    elif command == "next":
                        ids = list(self.episodes)
                        index = ids.index(self.episode["id"]) + 1
                        if index < len(ids):
                            self.open(ids[index])
                        else:
                            self.mode, self.review = "complete", None
                            self.note = "Queue complete"
                elif self.mode == "review" and request.get("review") == self.review:
                    if command == "seek":
                        self.seek(request["frame"])
                    elif command == "takeover" and request["frame"] == self.frame:
                        self.mode = "correction"
                        self.running = tracked
                        self.event = "started" if tracked else None
                        self.contact = self.plunger > 0
                    elif command == "exit":
                        self.mode, self.review = "idle", None
                self.error = None
            except (KeyError, ValueError) as error:
                self.error = str(error)

    def correct(self, state: dict, position: np.ndarray, rotation: np.ndarray):
        _, tip, tip_rotation, jacobian = self.robot.pose(self.angles, self.jaw)
        _, head_rotation = controller_pose(state.get("head"))
        squeeze = state.get("squeeze", 0)
        yaw = state.get("scene_yaw")
        engaged = isinstance(squeeze, (int, float)) and squeeze > 0.5
        delta, turn = self.mapper.update(engaged, position, rotation, head_rotation, tip, mat_to_quat(tip_rotation),
                                         yaw if isinstance(yaw, (int, float)) and np.isfinite(yaw) else None)
        if not engaged:
            self.mapper.reset()
            return
        correction = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + np.eye(6) * 0.006, np.r_[delta, turn])
        self.angles = np.clip(self.angles + np.clip(correction, -0.06, 0.06), *self.robot.limits.T)
        trigger = state.get("trigger", 0)
        self.jaw = 0 if isinstance(trigger, (float, int)) and trigger > 0.6 else 0.0085
        _, current_tip, _, _ = self.robot.pose(self.angles, self.jaw)
        near = np.linalg.norm(self.centers - current_tip[:2], axis=1) <= self.radius
        crossed = (tip[2] >= self.head_z - 0.004) and current_tip[2] <= self.head_z
        self.contact = near & (self.contact | crossed) & (current_tip[2] <= self.head_z)
        self.plunger = np.where(self.contact, np.clip(self.head_z - current_tip[2], 0, self.travel), 0)
        self.recorded.append({"t": time.monotonic(), "joints_deg": np.rad2deg(self.angles).tolist(),
                              "jaw_m": self.jaw, "tip_m": current_tip.tolist(), "button_travel_m": self.plunger.tolist()})
        if self.plunger[BUTTONS.index(self.episode["target"])] >= self.travel * 0.9:
            self.finish()

    def finish(self):
        self.output.mkdir(parents=True, exist_ok=True)
        name = f"button-{self.episode['id']}-frame-{self.frame}-{uuid4().hex[:8]}.json"
        start_time = self.recorded[0]["t"]
        for sample in self.recorded:
            sample["t"] -= start_time
        result = {"episode": self.episode["id"], "frame": self.frame, "target": self.episode["target"],
                  "contact_model": "geometric", "layout": self.layout, "samples": self.recorded}
        target = self.output / name
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(result), encoding="utf-8")
        temporary.replace(target)
        self.saved += 1
        self.event = "success"
        self.show_saved(target)
        print(f"Saved correction {name}", flush=True)

    def show_saved(self, path: Path):
        self.saved_file = path
        self.running, self.mode, self.review = False, "saved", uuid4().hex
        self.upload_state = "disabled" if self.local_only else "ready"
        self.note = "Saved locally"

    def resume_saved(self, name: str):
        path = self.output / name
        if path.parent.resolve() != self.output.resolve() or not path.match("button-*-frame-*.json"):
            raise ValueError("Choose a saved correction in the output directory.")
        record = json.loads(path.read_text(encoding="utf-8"))
        self.open(str(record["episode"]))
        self.seek(record["frame"])
        last = record["samples"][-1]
        self.angles = np.deg2rad(last["joints_deg"])
        self.jaw = last["jaw_m"]
        self.plunger = np.array(last["button_travel_m"])
        self.show_saved(path)

    def step(self):
        state, age = self.server.latest()
        state = state if state and age < 0.3 else {}
        position, rotation = controller_pose(state.get("ctrl"))
        self.commands(position is not None)
        buttons = state.get("buttons")
        buttons = buttons if isinstance(buttons, dict) else {}
        a, b = bool(buttons.get("a")), bool(buttons.get("b"))
        if self.mode == "correction":
            if b and not self.previous_b:
                self.open(self.episode["id"])
            elif a and not self.previous_a:
                self.running = not self.running
                self.event = "started" if self.running else "paused"
                self.mapper.reset()
            if self.running and position is not None:
                self.correct(state, position, rotation)
            elif position is None:
                self.mapper.reset()
        self.previous_a, self.previous_b = a, b
        frames, tip, _, _ = self.robot.pose(self.angles, self.jaw)
        rows = [np.r_[frames[name][0], mat_to_quat(frames[name][1])] for name in self.robot.links]
        rows += [(x, y, self.head_z - travel, 0, 0, 0, 1) for (x, y), travel in zip(self.centers, self.plunger)]
        self.server.broadcast_binary(struct.pack("<I", self.scene_id) + np.asarray(rows, dtype="<f4").tobytes())
        return tip

    def status(self, tip: np.ndarray):
        summaries = [{"id": episode["id"], "steps": len(episode["frames"]) - 1,
                      "step_dt": 1 / 15, "reason": f"{episode['target']} button · {episode['reason']}"}
                     for episode in self.episodes.values()]
        depth = self.plunger[BUTTONS.index(self.episode["target"])]
        self.server.broadcast({"type": "status", "running": self.running, "event": self.event, "ok": self.saved,
                               "button": {"target": self.episode["target"], "depth_mm": 1000 * depth,
                                          "travel_mm": 1000 * self.travel, "actuated": bool(depth >= 0.9 * self.travel),
                                          "camera": bool(getattr(self.server, "camera_frames", {})),
                                          "upload_state": self.upload_state if self.mode == "saved" else None},
                               "engaged": self.mapper.engaged, "gripper": "closed" if self.jaw == 0 else "open",
                               "ee": tip.tolist(), "note": self.note, "steps_per_s": STEP_HZ,
                               "has_actions": self.mode == "correction" and bool(self.recorded),
                               "recovery": {"mode": self.mode, "episode": self.episode["id"], "episodes": summaries,
                                            "review": self.review, "frame": self.frame, "saved": self.saved, "error": self.error}})
        self.event = None


class ReplayServer(QuestServer):
    """Serve recorded side-camera frames alongside the reconstructed scene."""

    def __init__(self, recording: Path, port: int):
        super().__init__(host="127.0.0.1", port=port)
        self.camera_frames = {}
        archive = recording if recording.suffix == ".parquet" else recording.with_name("data.parquet")
        if archive.is_file():
            import pyarrow.parquet as parquet
            camera = "observation.images.side"
            for batch in parquet.ParquetFile(archive).iter_batches(columns=["episode_index", "frame_index", camera]):
                for row in batch.to_pylist():
                    self.camera_frames[f"/frames/{row['episode_index']}/{row['frame_index']}"] = row[camera]["bytes"]

    async def _static(self, writer: asyncio.StreamWriter, path: str) -> None:
        payload = self.camera_frames.get(path)
        if payload:
            mime = "image/png" if payload.startswith(b"\x89PNG") else "image/jpeg"
            await self._respond(writer, "200 OK", mime, payload)
        else:
            await super()._static(writer, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Antioch data.parquet or compact replay JSON")
    parser.add_argument("--export", type=Path, help="Export the replay data without camera images")
    parser.add_argument("--output", type=Path, default=Path("datasets/quest/button-corrections"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--local-only", action="store_true", help="Disable the Upload to Antioch button")
    parser.add_argument("--resume-correction", metavar="FILENAME", help="Open a locally saved correction for upload or review")
    args = parser.parse_args()
    episodes = load_recording(args.recording)
    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        args.export.write_text(json.dumps(episodes, separators=(",", ":")), encoding="utf-8")
        return
    server = ReplayServer(args.recording, args.port)
    replay = ButtonReplay(server, ReBot(ROBOT), episodes, args.output, local_only=args.local_only)
    if args.resume_correction:
        replay.resume_saved(args.resume_correction)
    server.start()
    print(f"[quest] serving {len(episodes)} ReBot episodes on port {args.port}", flush=True)
    try:
        tick = 0
        while True:
            started = time.monotonic()
            tip = replay.step()
            if tick % 3 == 0 or replay.event:
                replay.status(tip)
            tick += 1
            time.sleep(max(0, 1 / STEP_HZ - (time.monotonic() - started)))
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        replay.uploader.shutdown()


if __name__ == "__main__":
    main()
