# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["lerobot[dataset]==0.7.0", "panda3d==1.10.16", "torch==2.9.1", "torchvision==0.24.1", "torchcodec==0.9.1"]
# [tool.uv.sources]
# torch = [{ index = "pytorch-cpu", marker = "sys_platform != 'darwin'" }]
# torchvision = [{ index = "pytorch-cpu", marker = "sys_platform != 'darwin'" }]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Build a LeRobot dataset from saved Quest button corrections using both URDF cameras."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch  # Initialize the Windows torch DLLs before loading Panda3D.
from panda3d import core as p3

from replay_button import BUTTONS, ROBOT, ReBot, button_scene_parts

FPS = 15
WIDTH, HEIGHT = 1280, 720
CAMERAS = {"wrist": 90, "side": 110}
JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos",
          "wrist_yaw.pos", "wrist_roll.pos", "gripper.pos"]
REPO_ID = "botbowl/b601-quest-button-corrections"


def resample(correction, layout):
    samples = correction["samples"]
    times = np.array([s["t"] for s in samples], dtype=float)
    angles = np.array([s["joints_deg"] for s in samples], dtype=float)
    jaws = np.array([s["jaw_m"] for s in samples], dtype=float)
    travel = np.array([s["button_travel_m"] for s in samples], dtype=float)
    if (len(samples) < 2 or angles.shape != (len(times), 6) or travel.shape != (len(times), 2)
            or not all(np.isfinite(a).all() for a in (times, angles, jaws, travel))
            or (np.diff(times) <= 0).any() or (jaws < 0).any() or (jaws > 0.0085001).any()):
        raise ValueError("Invalid correction timestamps, joint positions, jaw width or button travel")
    stroke = float(layout["travel_mm"]) / 1000
    if (not np.isfinite(stroke) or stroke <= 0 or (travel < 0).any() or (travel > stroke + 1e-6).any()
            or travel[-1, BUTTONS.index(correction["target"])] < 0.9 * stroke - 1e-7):
        raise ValueError("Correction does not end with a valid geometric target press")
    # Anchor the grid at the press so the final successful state is retained.
    grid = times[-1] - np.arange(int(np.floor((times[-1] - times[0]) * FPS)) + 1)[::-1] / FPS
    if len(grid) < 2:
        raise ValueError("Correction is shorter than one training interval")
    def interpolate(values):
        return np.column_stack([np.interp(grid, times, column) for column in values.T])
    # The editor commands the jaw discretely. Hold the last setting between samples.
    jaw = jaws[np.searchsorted(times, grid, side="right").clip(1, len(times)) - 1]
    states = np.column_stack([interpolate(angles), jaw * (32 / 0.0085)]).astype("float32")
    return grid, states, jaw, interpolate(travel)


def pose_matrix(position, rotation):
    mat = np.eye(4)
    mat[:3, :3] = rotation.T
    mat[3, :3] = position
    return p3.Mat4(*mat.ravel().tolist())


class Cameras:
    """Headless TinyDisplay rasterizer using the replay meshes and optical link transforms."""
    def __init__(self, robot):
        from direct.showbase.ShowBase import ShowBase

        p3.loadPrcFileData("", f"load-display p3tinydisplay\nwindow-type offscreen\naudio-library-name null\nwin-size {WIDTH} {HEIGHT}\nnotify-level warning")
        self.base = ShowBase(windowType="offscreen")
        self.base.setBackgroundColor(0.39, 0.42, 0.45)
        self.base.camLens.setNearFar(0.001, 20)
        self.robot = robot
        self.scene = self.base.render.attachNewNode("button-scene")
        # Panda camera axes in the URDF optical frame: right, forward, up.
        self.to_optical = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])

    def layout(self, layout):
        self.scene.removeNode()
        self.scene = self.base.render.attachNewNode("button-scene")
        self.bodies = [self.scene.attachNewNode(name) for name in [*self.robot.links, *BUTTONS]]
        self.layout_info = layout
        for part in button_scene_parts(self.robot, layout):
            triangles = np.asarray(part.positions[part.indices.reshape(-1)], dtype=np.float32).reshape(-1, 3, 3)
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            light = 0.60 + 0.40 * np.abs(normals @ np.array([0.32, -0.48, 0.82]))
            rgb = (255 * np.clip(np.sqrt(part.color) * light[:, None], 0, 1)).astype(np.uint8)
            fmt = p3.GeomVertexFormat()
            for name, width, dtype, contents in (("vertex", 3, p3.Geom.NTFloat32, p3.Geom.CPoint),
                                                   ("color", 4, p3.Geom.NTUint8, p3.Geom.CColor)):
                array = p3.GeomVertexArrayFormat()
                array.addColumn(name, width, dtype, contents)
                fmt.addArray(array)
            vertices = p3.GeomVertexData("mesh", p3.GeomVertexFormat.registerFormat(fmt), p3.Geom.UHStatic)
            vertices.setNumRows(3 * len(triangles))
            vertices.modifyArray(0).modifyHandle().setData(triangles.tobytes())
            rgba = np.column_stack((rgb, np.full(len(rgb), 255, np.uint8)))
            vertices.modifyArray(1).modifyHandle().setData(rgba.repeat(3, axis=0).tobytes())
            primitive = p3.GeomTriangles(p3.Geom.UHStatic)
            primitive.setIndexType(p3.Geom.NTUint32)
            primitive.addConsecutiveVertices(0, len(triangles) * 3)
            geom = p3.Geom(vertices)
            geom.addPrimitive(primitive)
            node = p3.GeomNode("triangles")
            node.addGeom(geom)
            parent = self.scene if part.body < 0 else self.bodies[part.body]
            parent.attachNewNode(node).setTwoSided(True)

    def render(self, state, jaw, depths):
        frames, _, _, _ = self.robot.pose(np.deg2rad(state[:6]), jaw)
        for body, link in zip(self.bodies, self.robot.links):
            body.setMat(pose_matrix(*frames[link]))
        for i, name in enumerate(BUTTONS):
            xy = self.layout_info["centres_m"][name]
            self.bodies[len(self.robot.links) + i].setPos(*xy, self.layout_info["head_top_m"] - depths[i])
        views = {}
        for name, hfov in CAMERAS.items():
            origin, rotation = frames[f"{name}_optical_frame"]
            self.base.cam.setMat(pose_matrix(origin, rotation @ self.to_optical))
            vfov = np.degrees(2 * np.arctan(np.tan(np.radians(hfov / 2)) * HEIGHT / WIDTH))
            self.base.camLens.setFov(hfov, float(vfov))
            self.base.graphicsEngine.renderFrame()
            image = self.base.win.getScreenshot()
            rgb = np.frombuffer(image.getRamImageAs("RGB"), dtype=np.uint8)
            views[f"observation.images.{name}"] = rgb.reshape(HEIGHT, WIDTH, 3)[::-1].copy()
        return views


def build(job, root):
    from lerobot.datasets import LeRobotDataset

    features = {key: {"dtype": "float32", "shape": (7,), "names": JOINTS} for key in ("observation.state", "action")}
    for name in CAMERAS:
        features[f"observation.images.{name}"] = {
            "dtype": "image", "shape": (HEIGHT, WIDTH, 3), "names": ["height", "width", "channels"]}
    dataset = LeRobotDataset.create(REPO_ID, FPS, features, root=root, use_videos=False,
                                    robot_type="seeed_b601_rs_follower", video_backend="pyav")
    cameras = Cameras(ReBot(ROBOT))
    lineage = []
    for i, item in enumerate(job):
        path = Path(item["path"])
        print("Rendering", path.name, flush=True)
        contents = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != item["sha256"]:
            raise ValueError(f"{path.name} changed during export")
        correction = json.loads(contents)
        raw = root / "corrections"
        raw.mkdir(exist_ok=True)
        (raw / path.name).write_bytes(contents)
        layout = item["layout"]
        grid, states, jaw, depths = resample(correction, layout)
        cameras.layout(layout)
        for j, state in enumerate(states):
            dataset.add_frame({"observation.state": state, "action": states[min(j + 1, len(states) - 1)],
                               "task": f"Press the {correction['target']} red button.",
                               **cameras.render(state, jaw[j], depths[j])})
        dataset.save_episode()
        lineage.append({"episode_index": i, "source_episode": correction["episode"],
                        "source_frame": correction["frame"], "target": correction["target"],
                        "raw": path.name, "sha256": item["sha256"], "layout": layout,
                        "source_time_range_s": [grid[0], grid[-1]], "frames": len(states),
                        "peak_button_travel_mm": (1000 * depths.max(axis=0)).tolist()})
    cameras.base.destroy()
    dataset.finalize()
    imported = LeRobotDataset(REPO_ID, root=root, video_backend="pyav")
    if imported.num_episodes != len(job) or len(imported) != sum(e["frames"] for e in lineage):
        raise ValueError("LeRobot reloaded different episode or frame counts")
    offset = 0
    for entry in lineage:
        for index in (offset, offset + entry["frames"] - 1):
            frame = imported[index]
            for name in CAMERAS:
                image = frame[f"observation.images.{name}"]
                if tuple(image.shape) != (3, HEIGHT, WIDTH) or torch.amax(image) == torch.amin(image):
                    raise ValueError(f"Invalid {name} camera at frame {index}")
        offset += entry["frames"]
    (root / "corrections" / "manifest.json").write_text(json.dumps({
        "fps": FPS, "contact_model": "geometric", "images": "Synthetic URDF optical views rendered at the corrected pose",
        "action": "Absolute next pose in degrees, final frame holds",
        "gripper": "Replay mapping, 0.0085 m open corresponds to 32 degrees",
        "episodes": lineage}, indent=2), encoding="utf-8")
    print(f"Verified {len(imported)} frames in {len(job)} episodes with LeRobot", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    build(json.loads(args.job.read_text(encoding="utf-8")), args.root)
