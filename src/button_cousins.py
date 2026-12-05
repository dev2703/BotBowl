"""
Digital cousins of the B601-RS button-press dataset, with injected failures and
scripted expert corrections, recorded in the dataset's own schema.

    antioch scenario run button_replay_calibration
    antioch scenario run button_failure_cousins --case probe
    antioch suite run button_cousins          # 10 shards x 10 episodes

The real dataset (thehanazhang/b601-button-press-pi05) has 87 hand-guided
presses and one visible miss, and switch actuation was never measured. Here the
two buttons are sprung plungers placed where src/button_calibration.py found the
real press points, and each cousin varies that layout, the buttons, the lights
and the start pose (taken from a real episode). Each episode runs one failure
mode from Alloy's ranking (config/button_cousins.yaml) as a scripted stand-in for
the policy, a supervisor detects the failure from measured plunger travel and
tip motion, and a scripted expert takes over from that state and presses the
right button. Every frame records who was in control and how far each plunger
went, so the rollouts carry the actuation labels the real data lacks.

The injected failures are not rollouts of the pi0.5 baseline: they imitate the
observable effect of each mode. The expert is damped least squares IK on the
jaw tip, not a human.
"""

from __future__ import annotations

import copy
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import antioch
from estop_assets import INCH, ROBOT_PRIM, build_estop_scene, estop_travel_mm, load_config, step

if TYPE_CHECKING:
    import numpy as np
    from isaaclab.assets import Articulation
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COUSINS_PATH = PROJECT_ROOT / "config" / "button_cousins.yaml"
CALIBRATION_PATH = PROJECT_ROOT / "config" / "button_calibration.json"
SIDES = ("left", "right")
TASKS = {"left": 0, "right": 1}  # the dataset's tasks.parquet order
GRIPPER_MAX_M = 0.0085
GRIPPER_MAX_DEG = 90.0  # assumed: dataset gripper 0-90 deg maps linearly onto 0-8.5 mm per jaw
CONTROL = {"policy": 0, "expert": 1, "safety_stop": 2, "settle": 3, "teleop": 4}

logger = antioch.Logger("button_cousins")

def load_cousins(path: Path = COUSINS_PATH) -> dict[str, Any]:
    """
    Read the cousin configuration.

    :param path: YAML file.
    :return: The parsed configuration.
    """

    import yaml

    return yaml.safe_load(path.read_text())


def load_calibration(path: Path = CALIBRATION_PATH) -> dict[str, Any]:
    """
    Read the layout derived from the real dataset.

    :param path: JSON file written by src/button_calibration.py.
    :return: The calibration document.
    """

    return json.loads(path.read_text())


def failure_schedule(cousins: dict[str, Any], seed: int) -> list[str]:
    """
    The failure mode of every episode, in global episode order.

    :param cousins: The cousin configuration.
    :param seed: Shuffle seed; the same seed gives the same assignment.
    :return: One mode name per episode, ``count`` of each.
    """

    import numpy as np

    modes = [name for name, spec in cousins["failures"].items() for _ in range(int(spec["count"]))]
    order = np.random.default_rng(seed).permutation(len(modes))
    return [modes[i] for i in order]


# --- small quaternion helpers, XYZW like Isaac Lab -------------------------------------


def quat_mul(a: list[float], b: list[float]) -> list[float]:
    """
    Hamilton product of XYZW quaternions.

    :param a: Left factor.
    :param b: Right factor.
    :return: a * b.
    """

    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


def quat_axis_angle(axis: list[float], angle: float) -> list[float]:
    """
    XYZW quaternion for a rotation about an axis.

    :param axis: Rotation axis (normalised here).
    :param angle: Radians.
    :return: The quaternion.
    """

    n = math.sqrt(sum(v * v for v in axis))
    s = math.sin(angle / 2.0) / n
    return [axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle / 2.0)]


def quat_slerp(a: list[float], b: list[float], f: float) -> list[float]:
    """
    Spherical interpolation of XYZW quaternions.

    :param a: Start.
    :param b: End.
    :param f: Fraction 0..1.
    :return: The interpolated quaternion.
    """

    dot = sum(x * y for x, y in zip(a, b, strict=True))
    if dot < 0.0:
        b, dot = [-v for v in b], -dot
    if dot > 0.9995:
        q = [x + (y - x) * f for x, y in zip(a, b, strict=True)]
    else:
        theta = math.acos(dot)
        sa, sb = math.sin((1.0 - f) * theta) / math.sin(theta), math.sin(f * theta) / math.sin(theta)
        q = [sa * x + sb * y for x, y in zip(a, b, strict=True)]
    n = math.sqrt(sum(v * v for v in q))
    return [v / n for v in q]


def quat_angle_deg(a: list[float], b: list[float]) -> float:
    """
    Angle between two XYZW orientations.

    :param a: First.
    :param b: Second.
    :return: Degrees.
    """

    dot = abs(sum(x * y for x, y in zip(a, b, strict=True)))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))


def wxyz_to_xyzw(q: list[float]) -> list[float]:
    """
    Reorder a WXYZ quaternion as XYZW.

    :param q: [w, x, y, z].
    :return: [x, y, z, w].
    """

    return [q[1], q[2], q[3], q[0]]


def quat_rotate_inverse(q: list[float], v: list[float]) -> list[float]:
    """
    Express a world vector in a body's frame.

    :param q: The body's orientation, XYZW.
    :param v: World vector.
    :return: The vector in the body frame.
    """

    conj = [-q[0], -q[1], -q[2], q[3]]
    r = quat_mul(quat_mul(conj, [v[0], v[1], v[2], 0.0]), q)
    return r[:3]


def tool_axis(calibration: dict[str, Any], side: str) -> list[float]:
    """
    The gripper body's axis toward the jaw tip, in its own frame.

    :param calibration: The calibration document.
    :param side: Which medoid press to read it from (both agree).
    :return: Unit vector.
    """

    button = calibration["buttons"][side]
    world = [a - b for a, b in zip(button["medoid_tip_m"], button["medoid_gripper_end_m"], strict=True)]
    body = quat_rotate_inverse(wxyz_to_xyzw(button["gripper_end_wxyz"]), world)
    n = math.sqrt(sum(v * v for v in body))
    return [v / n for v in body]


def smooth(f: float) -> float:
    """
    Ease in and out.

    :param f: 0..1.
    :return: Smoothstep of f.
    """

    f = min(1.0, max(0.0, f))
    return f * f * (3.0 - 2.0 * f)


# --- layout ----------------------------------------------------------------------------


@dataclass
class Layout:
    """
    One shard's physical layout: where the buttons are and how they are built.

    Positions are in the arm base frame, as in the calibration.
    """

    centres: dict[str, list[float]]
    estop: dict[str, Any]
    table_scale: float

    @property
    def head_top_m(self) -> float:
        """
        Cap top at rest above the table (and the arm base).

        :return: Height in metres.
        """

        e = self.estop
        return (e["height_in"] + e["plate_thickness_in"] + e["travel_in"] + e["head_clearance_in"] + e["head_thickness_in"]) * INCH

    @property
    def head_diameter_in(self) -> float:
        """
        The cap's diameter.

        :return: Inches.
        """

        return self.estop["head_diameter_in"]

    @property
    def travel_m(self) -> float:
        """
        The plunger stroke in metres.

        :return: Stroke.
        """

        return self.estop["travel_in"] * INCH


def nominal_layout(cousins: dict[str, Any], calibration: dict[str, Any]) -> Layout:
    """
    The layout exactly as calibrated, with the configured button.

    :param cousins: The cousin configuration.
    :param calibration: The calibration document.
    :return: The layout.
    """

    centres = {side: list(calibration["buttons"][side]["press_tip_m"][:2]) for side in SIDES}
    return Layout(centres, dict(load_config(PROJECT_ROOT / cousins["button"]["source"])["estop"]), 1.0)


def sample_layout(cousins: dict[str, Any], calibration: dict[str, Any], rng: np.random.Generator) -> Layout:
    """
    A cousin of the calibrated layout.

    :param cousins: The cousin configuration.
    :param calibration: The calibration document.
    :param rng: Random source.
    :return: The layout.
    """

    spec = cousins["cousins"]["layout"]
    layout = nominal_layout(cousins, calibration)
    jitter = spec["button_xy_jitter_m"]
    calibrated = layout.centres
    while True:
        layout.centres = {side: [c + float(rng.uniform(-jitter, jitter)) for c in xy] for side, xy in calibrated.items()}
        if math.dist(layout.centres["left"], layout.centres["right"]) >= spec["min_centre_spacing_m"]:
            break
    layout.estop["height_in"] += float(rng.uniform(-spec["housing_height_jitter_in"], spec["housing_height_jitter_in"]))
    layout.estop["head_diameter_in"] += float(rng.uniform(-spec["head_diameter_jitter_in"], spec["head_diameter_jitter_in"]))
    layout.table_scale = 1.0 + float(rng.uniform(-spec["table_hue_jitter"], spec["table_hue_jitter"]))
    return layout


def scene_config(cousins: dict[str, Any], layout: Layout, start_deg: list[float]) -> dict[str, Any]:
    """
    The e-stop scene configuration rewritten for the button rig.

    :param cousins: The cousin configuration.
    :param layout: Where the buttons go and their build.
    :param start_deg: The arm's first pose: J1-J6 and gripper in dataset degrees.
    :return: A configuration for :func:`estop_assets.build_estop_scene`.
    """

    config = copy.deepcopy(load_config())
    # The arm base sits on the table top, so the base frame's z is height above the table.
    config["estop"] = dict(layout.estop)
    base_x, base_y = config["robot"]["base_xy_m"]
    config["estops"] = [{"name": f"button_{side}", "xy_m": [base_x + layout.centres[side][0], base_y + layout.centres[side][1]], "yaw_deg": 0.0} for side in SIDES]
    config["robot"]["joint_pos"] = {**{f"joint{i + 1}": float(start_deg[i]) for i in range(6)}, "gripper_joint1": gripper_m(start_deg[6])}
    config["table"]["gradient_stops"] = [[min(1.0, c * layout.table_scale) for c in stop] for stop in config["table"]["gradient_stops"]]
    config["simulation"] = {"physics_hz": cousins["simulation"]["physics_hz"], "device": cousins["simulation"]["device"], "render_every": 1}
    config["camera"] = {"eye_m": [0.55, -0.75, 1.15], "target_m": [0.05, 0.0, 0.8]}
    return config


def gripper_m(deg: float) -> float:
    """
    Dataset gripper degrees as sim jaw travel.

    :param deg: Gripper reading in degrees.
    :return: Travel of each jaw in metres.
    """

    return min(1.0, max(0.0, deg / GRIPPER_MAX_DEG)) * GRIPPER_MAX_M


# --- the rig at run time ---------------------------------------------------------------


class Rig:
    """
    The built scene with the arm, both buttons, IK and the two onboard cameras.
    """

    def __init__(
        self,
        simulation: SimulationContext,
        scene: InteractiveScene,
        buttons: list[Articulation],
        robot: Articulation,
        config: dict[str, Any],
        cousins: dict[str, Any],
        resolution: tuple[int, int] | None,
        overview: tuple[int, int] | None = None,
    ) -> None:
        import torch  # pyright: ignore[reportMissingImports]
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
        from pxr import Usd, UsdGeom

        self.simulation, self.scene, self.robot = simulation, scene, robot
        self.buttons = dict(zip(SIDES, buttons, strict=True))
        self.device = robot.device
        self.dt = simulation.get_physics_dt()
        self.base = (config["robot"]["base_xy_m"][0], config["robot"]["base_xy_m"][1], config["table"]["size_m"][2])
        body_ids, _ = robot.find_bodies("gripper_end")
        self.body = body_ids[0]
        self.jacobi_body = self.body - 1  # fixed base: no jacobian row for the root
        self.arm_ids, _ = robot.find_joints(["joint[1-6]"], preserve_order=True)
        self.grip_ids, _ = robot.find_joints(["gripper_joint1"])
        # The second jaw follows the first through a PhysX mimic joint: write both
        # when teleporting, or the mimic constraint fires the jaws apart.
        self.jaw_ids, _ = robot.find_joints(["gripper_joint1", "gripper_joint2"], preserve_order=True)
        limits = robot.data.soft_joint_pos_limits.torch[0, self.arm_ids]
        self.lower, self.upper = limits[:, 0], limits[:, 1]
        self.default_stiffness = robot.data.joint_stiffness.torch[:, self.arm_ids].clone()

        stage = antioch.stage()
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        gripper = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{ROBOT_PRIM}/gripper_end"))
        tip = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{ROBOT_PRIM}/gripper_end/sroi_mount_frame/tcp_tip"))
        offset = (tip * gripper.GetInverse()).ExtractTranslation()
        self.tip_offset = torch.tensor([[offset[0], offset[1], offset[2]]], device=self.device)
        self.ik = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls", ik_params={"lambda_val": cousins["attempt"]["ik_damping"]}),
            num_envs=1,
            device=self.device,
        )
        self.frozen_j4: float | None = None
        self.annotators: dict[str, Any] = {}
        if resolution:
            import omni.replicator.core as rep

            cameras = {prim.GetParent().GetName(): str(prim.GetPath()) for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT_PRIM)) if prim.IsA(UsdGeom.Camera)}
            for name in ("side", "wrist"):
                product = rep.create.render_product(cameras[f"{name}_optical_frame"], resolution)
                annotator = rep.AnnotatorRegistry.get_annotator("rgb")
                annotator.attach([product])
                self.annotators[name] = annotator
        if overview:
            # A fixed third-person camera for review videos; not part of the dataset's observations.
            import omni.replicator.core as rep
            from isaacsim.core.utils.viewports import set_camera_view

            path = "/World/OverviewCamera"
            camera = UsdGeom.Camera.Define(stage, path)
            camera.CreateFocalLengthAttr(18.0)
            camera.CreateClippingRangeAttr().Set((0.01, 100.0))
            # High, behind and to the arm's right: the arm does not hide the press, and the
            # dataset's "left" button stays on the image's left.
            view = cousins.get("overview_camera", {"eye_m": [-0.30, -0.62, 1.55], "target_m": [0.24, 0.0, 0.80]})
            set_camera_view(eye=list(view["eye_m"]), target=list(view["target_m"]), camera_prim_path=path)
            product = rep.create.render_product(path, overview)
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach([product])
            self.annotators["overview"] = annotator

    # measurements

    def tip_base(self) -> list[float]:
        """
        Where the jaw tip is, in the arm base frame.

        :return: [x, y, z] metres.
        """

        from isaaclab.utils.math import quat_apply

        pose = self.robot.data.body_link_pose_w.torch[:, self.body]
        tip = (pose[:, 0:3] + quat_apply(pose[:, 3:7], self.tip_offset))[0].tolist()
        return [tip[i] - self.base[i] for i in range(3)]

    def gripper_quat(self) -> list[float]:
        """
        The gripper body's world orientation.

        :return: XYZW.
        """

        return self.robot.data.body_link_pose_w.torch[0, self.body, 3:7].tolist()

    def joints_deg(self) -> list[float]:
        """
        The arm's state in dataset units.

        :return: J1-J6 in degrees and the gripper in dataset degrees.
        """

        q = self.robot.data.joint_pos.torch[0]
        arm = [math.degrees(float(q[i])) for i in self.arm_ids]
        return arm + [float(q[self.grip_ids[0]]) / GRIPPER_MAX_M * GRIPPER_MAX_DEG]

    def plungers_mm(self) -> dict[str, float]:
        """
        How far each button is pressed.

        :return: Side to depth in millimetres, positive when pressed.
        """

        return {side: -estop_travel_mm(button) for side, button in self.buttons.items()}

    # commands

    def command_tip(self, tip_base: list[float], quat: list[float], grip_m: float) -> None:
        """
        Aim the jaw tip at a point with the gripper body at an orientation.

        :param tip_base: Tip target in the base frame.
        :param quat: Gripper body orientation, XYZW (the base is not rotated).
        :param grip_m: Jaw travel.
        """

        import torch  # pyright: ignore[reportMissingImports]
        from isaaclab.utils.math import quat_apply

        q = torch.tensor([quat], device=self.device)
        tip = torch.tensor([[tip_base[i] + self.base[i] for i in range(3)]], device=self.device)
        self.ik.set_command(torch.cat((tip - quat_apply(q, self.tip_offset), q), dim=1))
        pose = self.robot.data.body_link_pose_w.torch[:, self.body]
        jacobian = self.robot.data.body_link_jacobian_w.torch[:, self.jacobi_body, :, :][:, :, self.arm_ids]
        joints = self.robot.data.joint_pos.torch[:, self.arm_ids]
        wanted = torch.max(torch.min(self.ik.compute(pose[:, 0:3], pose[:, 3:7], jacobian, joints), self.upper), self.lower)
        if self.frozen_j4 is not None:
            wanted[:, 3] = self.frozen_j4
        self.robot.set_joint_position_target_index(target=wanted, joint_ids=self.arm_ids)
        self.robot.set_joint_position_target_index(target=torch.full((1, 1), grip_m, device=self.device), joint_ids=self.grip_ids)

    def hold_here(self) -> None:
        """
        Command every arm joint to stay where it is measured now.
        """

        q = self.robot.data.joint_pos.torch[:, self.arm_ids].clone()
        self.robot.set_joint_position_target_index(target=q, joint_ids=self.arm_ids)

    def command_joints_deg(self, state_deg: list[float]) -> None:
        """
        Command a dataset-unit pose directly, with no IK.

        :param state_deg: J1-J6 and gripper in dataset degrees.
        """

        import torch  # pyright: ignore[reportMissingImports]

        arm = torch.tensor([[math.radians(v) for v in state_deg[:6]]], device=self.device)
        self.robot.set_joint_position_target_index(target=arm, joint_ids=self.arm_ids)
        self.robot.set_joint_position_target_index(target=torch.full((1, 1), gripper_m(state_deg[6]), device=self.device), joint_ids=self.grip_ids)

    def reset(self, start_deg: list[float], spring: float | None = None, stiffness_scale: float = 1.0) -> None:
        """
        Put the arm at a dataset pose at rest and release both buttons.

        :param start_deg: J1-J6 and gripper in dataset degrees.
        :param spring: Button spring stiffness, N/m; None keeps it.
        :param stiffness_scale: Arm drive stiffness relative to the asset's.
        """

        import torch  # pyright: ignore[reportMissingImports]

        arm = torch.tensor([[math.radians(v) for v in start_deg[:6]]], device=self.device)
        jaws = torch.full((1, 2), gripper_m(start_deg[6]), device=self.device)
        self.robot.write_joint_position_to_sim_index(position=arm, joint_ids=self.arm_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(arm), joint_ids=self.arm_ids)
        self.robot.write_joint_position_to_sim_index(position=jaws, joint_ids=self.jaw_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(jaws), joint_ids=self.jaw_ids)
        self.robot.write_joint_stiffness_to_sim_index(stiffness=self.default_stiffness * stiffness_scale, joint_ids=self.arm_ids)
        self.command_joints_deg(start_deg)
        for button in self.buttons.values():
            zero = torch.zeros((1, 1), device=self.device)
            button.write_joint_position_to_sim_index(position=zero, joint_ids=[0])
            button.write_joint_velocity_to_sim_index(velocity=zero, joint_ids=[0])
            if spring is not None:
                button.write_joint_stiffness_to_sim_index(stiffness=torch.full((1, 1), spring, device=self.device), joint_ids=[0])
        self.frozen_j4 = None
        self.ik.reset()

    def advance(self, render: bool) -> None:
        """
        One physics step.

        :param render: Whether to draw this step (needed before a camera capture).
        """

        step(self.simulation, self.scene, render=False)
        if render:
            # Headless, SimulationContext.render() only steps visualizers; the RTX
            # render products behind the onboard cameras update on Kit's app loop.
            # RTX hands back the previous frame's image on the first update;
            # a second update pairs each image with the state it shows.
            import omni.kit.app

            for _ in range(2):
                omni.kit.app.get_app().update()

    def capture(self) -> dict[str, np.ndarray]:
        """
        The onboard cameras' latest frames.

        :return: Camera name to an HxWx3 uint8 image.
        """

        import numpy as np

        frames = {}
        for name, annotator in self.annotators.items():
            data = annotator.get_data()
            image = np.asarray(data["data"] if isinstance(data, dict) else data)
            frames[name] = image[:, :, :3].copy() if image.ndim == 3 else np.zeros((1, 1, 3), np.uint8)
        return frames


def set_appearance(rng: np.random.Generator, cousins: dict[str, Any]) -> dict[str, float]:
    """
    Vary the lights and the caps' red, which need no rebuild.

    :param rng: Random source.
    :param cousins: The cousin configuration.
    :return: The values applied.
    """

    from pxr import Gf, UsdGeom

    spec = cousins["cousins"]["episode"]
    stage = antioch.stage()
    values = {"dome_intensity": float(rng.uniform(*spec["dome_intensity"])), "key_intensity": float(rng.uniform(*spec["key_intensity"])), "head_red": float(rng.uniform(*spec["head_red"]))}
    for path, key in (("/World/DomeLight", "dome_intensity"), ("/World/KeyLight", "key_intensity")):
        prim = stage.GetPrimAtPath(path)
        if prim and prim.GetAttribute("inputs:intensity"):
            prim.GetAttribute("inputs:intensity").Set(values[key])
    for side in SIDES:
        prim = stage.GetPrimAtPath(f"/World/envs/env_0/EStops/button_{side}/Button/head")
        if prim:
            UsdGeom.Gprim(prim).GetDisplayColorAttr().Set([Gf.Vec3f(values["head_red"], 0.05, 0.04)])
    return values


# --- plans -----------------------------------------------------------------------------


@dataclass
class Waypoint:
    """
    One leg of a tip path: arrive at ``end`` after ``seconds``.
    """

    end: list[float]
    seconds: float
    label: str


@dataclass
class Plan:
    """
    A timed tip path with an orientation and jaw opening along it.

    ``quat_at`` and ``grip_at`` default to constants; failure modes replace
    them. ``hold_every`` samples the path at that period (stop-go motion).
    """

    start: list[float]
    legs: list[Waypoint]
    quat: list[float]
    grip: float
    quat_at: Any = None
    grip_at: Any = None
    tip_at: Any = None
    hold_every: float = 0.0

    @property
    def seconds(self) -> float:
        """
        Total duration.

        :return: Seconds.
        """

        return sum(leg.seconds for leg in self.legs)

    def path(self, t: float) -> tuple[list[float], str]:
        """
        The tip target along the legs.

        :param t: Seconds since the plan started.
        :return: Target and the current leg's label.
        """

        previous = self.start
        for leg in self.legs:
            if t < leg.seconds:
                f = smooth(t / leg.seconds)
                return [a + (b - a) * f for a, b in zip(previous, leg.end, strict=True)], leg.label
            t -= leg.seconds
            previous = leg.end
        return list(self.legs[-1].end), "done"

    def target(self, t: float) -> tuple[list[float], list[float], float, str]:
        """
        Everything to command at time t.

        :param t: Seconds since the plan started.
        :return: Tip target, gripper orientation XYZW, jaw travel, leg label.
        """

        sample = math.floor(t / self.hold_every) * self.hold_every if self.hold_every > 0 else t
        tip, label = self.tip_at(sample) if self.tip_at else self.path(sample)
        _, label = self.path(t)
        quat = self.quat_at(t) if self.quat_at else self.quat
        grip = self.grip_at(t) if self.grip_at else self.grip
        return tip, quat, grip, label


def attempt_legs(attempt: dict[str, Any], centre: list[float], head_top: float, bottom: float, slow: float = 1.0) -> list[Waypoint]:
    """
    Hover over a point, press down to a depth, hold, and lift back.

    :param attempt: The ``attempt`` configuration.
    :param centre: [x, y] in the base frame.
    :param head_top: Cap top height at rest.
    :param bottom: Tip height at the bottom of the press.
    :param slow: Factor on the press and release durations.
    :return: The legs.
    """

    hover = [centre[0], centre[1], head_top + attempt["hover_above_head_m"]]
    low = [centre[0], centre[1], bottom]
    return [
        Waypoint(hover, attempt["move_s"], "approach"),
        Waypoint(hover, attempt["dwell_s"], "align"),
        Waypoint(low, attempt["press_s"] * slow, "press"),
        Waypoint(low, attempt["hold_s"], "hold"),
        Waypoint(hover, attempt["release_s"] * slow, "release"),
        Waypoint(hover, attempt["dwell_s"], "clear"),
    ]


def measure_contact_z(rig: Rig, layout: Layout, cousins: dict[str, Any], calibration: dict[str, Any], side: str, start_deg: list[float], rest: dict[str, float]) -> float:
    """
    Commanded tip height at which the jaws first move a button, found by a slow probe press.

    The tool is tilted ~45 deg as in the real presses, so a jaw meets the cap
    before the tip point does; a depth aimed with the tip alone overshoots. The
    commanded height, not the measured one, is returned: the arm sags a few
    millimetres under gravity, and a later press is aimed with commands too.
    Leaves the arm wherever the probe ended: reset before recording.

    :param rig: The built scene.
    :param layout: The shard's layout.
    :param cousins: The cousin configuration.
    :param calibration: The calibration document.
    :param side: Which button.
    :param start_deg: The episode's start pose; its jaw opening is kept.
    :param rest: Each button's settled depth, mm.
    :return: Commanded tip height in the base frame, metres.
    """

    quat = wxyz_to_xyzw(calibration["buttons"][side]["gripper_end_wxyz"])
    grip = gripper_m(start_deg[6])
    hover = [layout.centres[side][0], layout.centres[side][1], layout.head_top_m + 0.02]
    plan = Plan(rig.tip_base(), [Waypoint(hover, 1.5, "probe_hover"), Waypoint(hover, 0.3, "probe_dwell")], quat, grip)
    t = 0.0
    while t < plan.seconds:
        tip, q, g, _ = plan.target(t)
        rig.command_tip(tip, q, g)
        rig.advance(render=False)
        t += rig.dt
    z = hover[2]
    while z > layout.head_top_m - layout.travel_m - 0.03:
        z -= 0.01 * rig.dt  # 10 mm/s
        rig.command_tip([hover[0], hover[1], z], quat, grip)
        rig.advance(render=False)
        if rig.plungers_mm()[side] - rest[side] > 0.3:
            return z
    return layout.head_top_m


def policy_plan(mode: str, target: str, layout: Layout, cousins: dict[str, Any], calibration: dict[str, Any], start_tip: list[float], start_grip: float, rng: np.random.Generator, contact_z: float | None = None) -> tuple[Plan, dict[str, Any]]:
    """
    The scripted stand-in for the policy, with one failure injected.

    :param mode: Failure mode name.
    :param target: The side the task asks for.
    :param layout: The shard's layout.
    :param cousins: The cousin configuration.
    :param calibration: The calibration document.
    :param start_tip: Tip position at the start, base frame.
    :param start_grip: Jaw travel at the start.
    :param rng: Random source.
    :param contact_z: Tip height where the jaws first move the target, for a shallow press.
    :return: The plan, and the values drawn for this failure.
    """

    attempt = cousins["attempt"]
    spec = cousins["failures"][mode]
    other = "right" if target == "left" else "left"
    quat = wxyz_to_xyzw(calibration["buttons"][target]["gripper_end_wxyz"])
    centre = list(layout.centres[target])
    bottom = layout.head_top_m - layout.travel_m - attempt["overpress_m"]
    drawn: dict[str, Any] = {}

    def offset(radius: float) -> list[float]:
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        return [radius * math.cos(angle), radius * math.sin(angle)]

    if mode == "lateral_miss":
        if rng.uniform() < spec["ep87_like_fraction"]:
            # ep 87: short by ~4 cm and past the cap's outer side (away from the other button).
            outward = 1.0 if target == "left" else -1.0
            delta = [-0.04 + float(rng.normal(0.0, 0.004)), outward * (0.02 + float(rng.normal(0.0, 0.003)))]
            drawn["variant"] = "ep87_like"
        else:
            delta = offset(float(rng.uniform(*spec["offset_m"])))
            drawn["variant"] = "radial"
        centre = [centre[0] + delta[0], centre[1] + delta[1]]
        drawn["offset_m"] = [round(v, 4) for v in delta]
    elif mode == "shallow_press":
        fraction = float(rng.uniform(*spec["depth_fraction"]))
        top = contact_z if contact_z is not None else layout.head_top_m
        bottom = top - fraction * layout.travel_m
        drawn.update(depth_fraction=round(fraction, 3), contact_tip_z_m=round(top, 4))
    elif mode == "wrong_button":
        centre = list(layout.centres[other])
        quat = wxyz_to_xyzw(calibration["buttons"][other]["gripper_end_wxyz"])
    legs = attempt_legs(attempt, centre, layout.head_top_m, bottom)
    plan = Plan(start_tip, legs, quat, start_grip)

    if mode == "hover_stall":
        hover = legs[0].end
        plan.legs = [legs[0], Waypoint(hover, spec["stall_s"] + 2.0, "stall")]
        phase = float(rng.uniform(0.0, 6.28))
        base_path = plan.path
        plan.tip_at = lambda t: (lambda p: ([p[0][0] + 0.001 * math.sin(3.0 * t + phase), p[0][1], p[0][2]], p[1]))(base_path(t))
    elif mode == "chunk_overshoot":
        sweep = float(rng.uniform(*spec["sweep_m"]))
        toward = [layout.centres[other][i] - layout.centres[target][i] for i in range(2)]
        norm = math.hypot(*toward)
        angle = float(rng.normal(0.0, 0.5))
        direction = [toward[0] / norm, toward[1] / norm]
        direction = [direction[0] * math.cos(angle) - direction[1] * math.sin(angle), direction[0] * math.sin(angle) + direction[1] * math.cos(angle)]
        # Aligned short of the cap, then one chunk carries the tip down and past it.
        hover, low = legs[1].end, legs[2].end
        before = [hover[0] - direction[0] * sweep * 0.5, hover[1] - direction[1] * sweep * 0.5, hover[2]]
        swept = [low[0] + direction[0] * sweep, low[1] + direction[1] * sweep, low[2]]
        legs[0] = Waypoint(before, attempt["move_s"], "approach")
        legs[1] = Waypoint(before, attempt["dwell_s"], "align")
        legs[2] = Waypoint(swept, attempt["press_s"], "press")
        legs[3] = Waypoint(swept, attempt["hold_s"], "hold")
        legs[4] = Waypoint([swept[0], swept[1], hover[2]], attempt["release_s"], "release")
        drawn["sweep_m"] = [round(direction[0] * sweep, 4), round(direction[1] * sweep, 4)]
    elif mode == "stale_observation":
        delta = offset(float(rng.uniform(*spec["offset_m"])))
        wrong = attempt_legs(attempt, [centre[0] + delta[0], centre[1] + delta[1]], layout.head_top_m, bottom)
        latency = float(rng.uniform(*spec["latency_s"]))
        stale = Plan(start_tip, wrong, quat, start_grip)
        fresh = Plan(start_tip, legs, quat, start_grip)
        plan.tip_at = lambda t: (stale if t < latency else fresh).path(t)
        plan.hold_every = float(rng.uniform(*spec["hold_s"]))
        drawn.update(offset_m=[round(v, 4) for v in delta], latency_s=round(latency, 2), hold_s=round(plan.hold_every, 2))
    elif mode == "wrist_gripper_drift":
        roll = math.radians(float(rng.uniform(*spec["roll_deg"])) * (1 if rng.uniform() < 0.5 else -1))
        pitch = math.radians(float(rng.uniform(*spec["pitch_deg"])))
        # Roll about the tool axis (gripper body to jaw tip), then pitch about an axis across it.
        axis = tool_axis(calibration, target)
        across = [axis[1] * 0.0 - axis[2] * 1.0, axis[2] * 0.0 - axis[0] * 0.0, axis[0] * 1.0 - axis[1] * 0.0]  # axis x (0, 1, 0)
        drifted = quat_mul(quat_mul(quat, quat_axis_angle(axis, roll)), quat_axis_angle(across, pitch))
        begin, end = attempt["move_s"] * 0.6, attempt["move_s"] + attempt["dwell_s"] + attempt["press_s"]
        plan.quat_at = lambda t: quat_slerp(quat, drifted, smooth((t - begin) / (end - begin)))
        plan.grip_at = lambda t: start_grip + (GRIPPER_MAX_M - start_grip) * smooth((t - begin) / (end - begin))
        drawn.update(roll_deg=round(math.degrees(roll), 1), pitch_deg=round(math.degrees(pitch), 1))
    elif mode == "j4_feedback_loss":
        drawn["loss_s"] = round(float(rng.uniform(*spec["loss_s"])), 2)
    return plan, drawn


def expert_plan(target: str, layout: Layout, cousins: dict[str, Any], calibration: dict[str, Any], from_tip: list[float], from_quat: list[float], from_grip: float, start_grip: float, mode: str) -> Plan:
    """
    The scripted expert's recovery: lift clear, then a slow, correct press.

    :param target: The side the task asks for.
    :param layout: The shard's layout.
    :param cousins: The cousin configuration.
    :param calibration: The calibration document.
    :param from_tip: Tip position at takeover, base frame.
    :param from_quat: Gripper orientation at takeover, XYZW.
    :param from_grip: Jaw travel at takeover.
    :param start_grip: Jaw travel the episode started with, restored on the way up.
    :param mode: The failure being corrected; a weak drive gets a deeper aim.
    :return: The plan.
    """

    attempt, expert = cousins["attempt"], cousins["expert"]
    clear = layout.head_top_m + attempt["hover_above_head_m"]
    lift = [from_tip[0], from_tip[1], max(from_tip[2], clear)]
    extra = expert["weak_drive_extra_overpress_m"] if mode == "weak_drive" else expert["extra_overpress_m"]
    bottom = layout.head_top_m - layout.travel_m - attempt["overpress_m"] - extra
    legs = [Waypoint(lift, expert["lift_s"], "recover_lift")] + attempt_legs(attempt, layout.centres[target], layout.head_top_m, bottom, slow=expert["slow_factor"])
    quat = wxyz_to_xyzw(calibration["buttons"][target]["gripper_end_wxyz"])
    plan = Plan(from_tip, legs, quat, start_grip)
    turn = expert["lift_s"] + attempt["move_s"]
    plan.quat_at = lambda t: quat_slerp(from_quat, quat, smooth(t / turn))
    plan.grip_at = lambda t: from_grip + (start_grip - from_grip) * smooth(t / expert["lift_s"])
    return plan


# --- one episode -----------------------------------------------------------------------


@dataclass
class Frame:
    """
    One recorded observation at the dataset rate.
    """

    state: list[float]
    images: dict[str, bytes]
    plungers: list[float]
    tip: list[float]
    control: int
    label: str


def encode_jpeg(image: np.ndarray, quality: int = 90) -> bytes:
    """
    JPEG bytes of an RGB image, like the dataset's captures.

    :param image: HxWx3 uint8.
    :param quality: JPEG quality.
    :return: The encoded image.
    """

    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(image).save(out, format="JPEG", quality=quality)
    return out.getvalue()


@dataclass
class TakeoverContext:
    """
    What a takeover controller knows when it is handed the arm.
    """

    target: str
    layout: Layout
    cousins: dict[str, Any]
    calibration: dict[str, Any]
    mode: str
    start_grip: float
    rest: dict[str, float]


class ScriptedTakeover:
    """
    The scripted expert as a teleop-style takeover: lift clear, re-aim, press slowly.

    A controller is handed the arm with :meth:`begin`, then :meth:`step` is
    called before every physics step until it reports done.
    """

    control = CONTROL["expert"]

    def __init__(self) -> None:
        self.plan: Plan | None = None
        self.bias = [0.0, 0.0, 0.0]
        self.gain = 0.0

    def begin(self, rig: Rig, context: TakeoverContext) -> None:
        """
        Plan the recovery from where the arm is now.

        :param rig: The built scene.
        :param context: The episode's target, layout and configuration.
        """

        self.plan = expert_plan(context.target, context.layout, context.cousins, context.calibration, rig.tip_base(), rig.gripper_quat(), gripper_m(rig.joints_deg()[6]), context.start_grip, context.mode)
        self.bias = [0.0, 0.0, 0.0]
        self.gain = context.cousins["expert"]["integral_gain"]

    def step(self, rig: Rig, t: float) -> tuple[str, bool]:
        """
        Command the arm for time t since the takeover.

        :param rig: The built scene.
        :param t: Seconds since :meth:`begin`.
        :return: The phase label and whether the correction is finished.
        """

        assert self.plan is not None
        tip, quat, grip, label = self.plan.target(t)
        # Like a person pushing harder when the arm lags: integrate the tip
        # error into the aim. The failing policy gets no such help.
        measured = rig.tip_base()
        self.bias = [max(-0.1, min(0.1, b + self.gain * rig.dt * (w - m))) for b, w, m in zip(self.bias, tip, measured, strict=True)]
        rig.command_tip([w + b for w, b in zip(tip, self.bias, strict=True)], quat, grip)
        return f"expert_{label}", t >= self.plan.seconds + 0.3

    def judged(self, label: str, t: float) -> bool:
        """
        Whether this moment counts toward the correction's verdict.

        The arm's momentum can carry a wrong press on while the takeover starts
        lifting, so the first lift does not count against it.

        :param label: The current phase label.
        :param t: Seconds since :meth:`begin`.
        :return: True to count button depths now.
        """

        return label != "expert_recover_lift"


def run_episode(
    rig: Rig,
    cousins: dict[str, Any],
    calibration: dict[str, Any],
    layout: Layout,
    mode: str,
    target: str,
    start: dict[str, Any],
    rng: np.random.Generator,
    capture: bool,
    takeover_with: Any = None,
    intervene: bool = True,
    on_step: Any = None,
) -> tuple[list[Frame], dict[str, Any]]:
    """
    Reset, run the failing policy until the supervisor takes over, then hand the arm over.

    :param rig: The built scene.
    :param cousins: The cousin configuration.
    :param calibration: The calibration document.
    :param layout: The shard's layout.
    :param mode: Failure mode.
    :param target: The side the task asks for.
    :param start: A real episode's first frame, ``joint_deg`` and ``episode``.
    :param rng: Random source for this episode.
    :param capture: Whether to record camera images.
    :param takeover_with: The controller handed the arm at takeover; the scripted expert when None.
    :param intervene: False lets the failing policy run on unassisted: the failure is still
        detected and labelled, but nobody takes over.
    :param on_step: Called after every physics step with the episode state (``t``, ``phase``,
        ``label``, ``depth_mm``, ``tip_m``, ``record``), to pace real time or stream status.
    :return: The recorded frames and the episode's labels and measurements.
    """

    controller = takeover_with or ScriptedTakeover()
    sim_cfg, sup = cousins["simulation"], cousins["supervisor"]
    stride = int(round(sim_cfg["physics_hz"] / sim_cfg["record_hz"]))
    other = "right" if target == "left" else "left"
    travel_mm = layout.travel_m * 1000.0
    spring = float(rng.uniform(*cousins["cousins"]["episode"]["spring_stiffness_n_per_m"]))
    appearance = set_appearance(rng, cousins)

    start_deg = list(start["joint_deg"])
    scale = float(rng.uniform(*cousins["failures"]["weak_drive"]["stiffness_scale"])) if mode == "weak_drive" else 1.0
    rig.reset(start_deg, spring=spring, stiffness_scale=scale)
    for _ in range(int(sim_cfg["settle_s"] / rig.dt)):
        rig.command_joints_deg(start_deg)
        rig.advance(render=False)
    start_tip = rig.tip_base()
    start_grip = gripper_m(start_deg[6])
    # Depth counts from where each button settled: a soft spring sags under the cap's weight.
    rest = rig.plungers_mm()
    contact_z = None
    if mode == "shallow_press":
        contact_z = measure_contact_z(rig, layout, cousins, calibration, target, start_deg, rest)
        rig.reset(start_deg, spring=spring, stiffness_scale=scale)
        for _ in range(int(sim_cfg["settle_s"] / rig.dt)):
            rig.command_joints_deg(start_deg)
            rig.advance(render=False)
        start_tip = rig.tip_base()
    plan, drawn = policy_plan(mode, target, layout, cousins, calibration, start_tip, start_grip, rng, contact_z)
    if mode == "weak_drive":
        drawn["stiffness_scale"] = round(scale, 3)
    nominal = Plan(start_tip, attempt_legs(cousins["attempt"], layout.centres[target], layout.head_top_m, layout.head_top_m - layout.travel_m - cousins["attempt"]["overpress_m"]), wxyz_to_xyzw(calibration["buttons"][target]["gripper_end_wxyz"]), start_grip)
    # Turn the wrist from its start orientation over the approach, as the real
    # demos do, instead of snapping it round on the first step.
    start_quat = rig.gripper_quat()
    turn_s = cousins["attempt"]["move_s"]
    for p_ in (plan, nominal):
        aim = p_.quat_at or (lambda t, q=p_.quat: q)
        p_.quat_at = lambda t, aim=aim: quat_slerp(start_quat, aim(t), smooth(t / turn_s))

    frames: list[Frame] = []
    phase, t, phase_t = "policy", 0.0, 0.0
    context = TakeoverContext(target, layout, cousins, calibration, mode, start_grip, rest)
    detected: dict[str, Any] | None = None
    takeover: dict[str, Any] | None = None
    deepest = {"policy": dict.fromkeys(SIDES, 0.0), "expert": dict.fromkeys(SIDES, 0.0)}
    first_deviation: int | None = None
    window: list[tuple[float, list[float]]] = []
    end_t: float | None = None
    safe_until = 0.0
    policy_end = min(plan.seconds, sup["policy_timeout_s"])
    index = 0
    while True:
        record = index % stride == 0
        label = phase
        if phase == "policy":
            tip, quat, grip, label = plan.target(phase_t)
            if mode == "j4_feedback_loss" and phase_t >= drawn["loss_s"] and rig.frozen_j4 is None:
                rig.frozen_j4 = float(rig.robot.data.joint_pos.torch[0, rig.arm_ids[3]])
            rig.command_tip(tip, quat, grip)
        elif phase == "safety_stop":
            rig.hold_here()
            label = "safety_stop"
            if t >= safe_until:
                rig.frozen_j4 = None
                phase, phase_t = "expert", 0.0
                controller.begin(rig, context)
        if phase == "expert":
            label, done = controller.step(rig, phase_t)
            if done and end_t is None:
                end_t = t
        rig.advance(render=record and capture)

        depth = {side: value - rest[side] for side, value in rig.plungers_mm().items()}
        judged = "policy" if phase == "policy" else ("expert" if phase == "expert" and controller.judged(label, phase_t) else None)
        for side in SIDES:
            if judged:
                deepest[judged][side] = max(deepest[judged][side], depth[side])
        tip_now = rig.tip_base()
        if record:
            if phase == "policy" and first_deviation is None:
                # Either the policy aims somewhere the nominal press would not, or the
                # arm fails to follow it (weak drive, a frozen J4) by a wider margin
                # than ordinary tracking lag.
                want, _, _, _ = nominal.target(phase_t)
                aimed, _, _, _ = plan.target(phase_t)
                if math.dist(aimed, want) > sup["deviation_m"] or math.dist(tip_now, want) > sup["execution_deviation_m"]:
                    first_deviation = len(frames)
            images = {name: encode_jpeg(image) for name, image in rig.capture().items()} if capture else {}
            control = CONTROL["safety_stop"] if phase == "safety_stop" else (controller.control if phase == "expert" else CONTROL["policy"])
            frames.append(Frame(rig.joints_deg(), images, [depth["left"], depth["right"]], tip_now, control, label))

        if on_step is not None:
            on_step({"t": t, "phase": phase, "label": label, "depth_mm": depth, "tip_m": tip_now, "record": record, "frame": len(frames) - 1, "takeover": takeover or detected})
        if phase == "policy" and not intervene and detected is not None:
            # Unassisted: let the failing plan play out, then stop.
            if phase_t >= policy_end + 0.5:
                end_t = t
        elif phase == "policy":
            reason = None
            actuated = deepest["policy"][target] >= sup["actuated_fraction"] * travel_mm
            window = [(wt, wp) for wt, wp in window if phase_t - wt <= sup["stall_window_s"]] + [(phase_t, tip_now)]
            moved = math.dist(window[0][1], tip_now) / max(phase_t - window[0][0], 1e-6)
            if mode == "j4_feedback_loss" and phase_t >= drawn["loss_s"] + cousins["failures"]["j4_feedback_loss"]["detect_s"]:
                reason = "feedback_timeout"
            elif depth[other] > sup["wrong_contact_mm"]:
                reason = "wrong_button_contact"
            elif not actuated and phase_t > cousins["attempt"]["move_s"] + 0.5 and phase_t - window[0][0] >= sup["stall_window_s"] * 0.99 and moved < sup["stall_speed_m_s"]:
                reason = "stall"
            elif phase_t >= policy_end:
                reason = "policy_succeeded" if actuated else "no_actuation"
            if reason and reason != "policy_succeeded" and not intervene:
                detected = {"reason": reason, "frame": len(frames), "time_s": round(t, 3), "tip_m": [round(v, 4) for v in tip_now], "intervened": False}
            elif reason == "policy_succeeded":
                takeover = {"reason": reason, "frame": None, "time_s": round(t, 3)}
                end_t = t
            elif reason:
                takeover = {"reason": reason, "frame": len(frames), "time_s": round(t, 3), "tip_m": [round(v, 4) for v in tip_now]}
                if reason == "feedback_timeout":
                    phase, safe_until = "safety_stop", t + cousins["failures"]["j4_feedback_loss"]["safe_stop_s"]
                    rig.hold_here()
                else:
                    phase, phase_t = "expert", -rig.dt
                    controller.begin(rig, context)
        t += rig.dt
        phase_t += rig.dt
        index += 1
        if end_t is not None and t >= end_t and (index % stride == 0):
            break
        if t > sup.get("episode_limit_s", 20.0) and getattr(controller, "time_limited", True):
            break

    corrected = None
    if takeover and takeover["reason"] != "policy_succeeded":
        end_depth = {side: value - rest[side] for side, value in rig.plungers_mm().items()}
        corrected = deepest["expert"][target] >= sup["actuated_fraction"] * travel_mm and deepest["expert"][other] < sup["wrong_contact_mm"] and end_depth[target] < 1.0
    info = {
        "failure_mode": mode,
        "target": target,
        "task": f"Press the {target} red button.",
        "start_from_real_episode": start["episode"],
        "drawn": drawn,
        "spring_n_per_m": round(spring, 1),
        "appearance": {k: round(v, 3) for k, v in appearance.items()},
        "takeover": takeover or detected,
        "intervened": takeover is not None and detected is None,
        "corrected_by": None if takeover is None or takeover["reason"] == "policy_succeeded" else type(controller).__name__,
        "first_deviation_frame": first_deviation,
        "policy_deepest_mm": {k: round(v, 2) for k, v in deepest["policy"].items()},
        "expert_deepest_mm": {k: round(v, 2) for k, v in deepest["expert"].items()},
        "travel_mm": round(travel_mm, 2),
        "failure_realised": bool((takeover and takeover["reason"] != "policy_succeeded") or detected),
        "corrected": corrected,
        "length": len(frames),
        # Run-length phase labels: [label, first frame], in order.
        "phases": [[f.label, k] for k, f in enumerate(frames) if k == 0 or f.label != frames[k - 1].label],
    }
    return frames, info


# --- dataset shard ---------------------------------------------------------------------


def write_shard(path: Path, episodes: list[tuple[int, list[Frame], dict[str, Any]]], fps: int) -> Path:
    """
    Write episodes as one Parquet file in the dataset's row layout.

    Actions are the next observed pose with a hold at the last frame, as in
    the real dataset. ``index`` is per shard; the merge renumbers it.

    :param path: File to write.
    :param episodes: Global episode index, frames, and labels.
    :param fps: Recording rate.
    :return: The path written.
    """

    import pyarrow as pa
    import pyarrow.parquet as pq

    columns: dict[str, list] = {k: [] for k in ("observation.state", "action", "observation.images.wrist", "observation.images.side", "timestamp", "frame_index", "episode_index", "index", "task_index", "sim.control_source", "sim.plunger_mm", "sim.tip_pos_m")}
    row = 0
    for episode, frames, info in episodes:
        for k, frame in enumerate(frames):
            columns["observation.state"].append(frame.state)
            columns["action"].append(frames[min(k + 1, len(frames) - 1)].state)
            for name in ("wrist", "side"):
                columns[f"observation.images.{name}"].append({"bytes": frame.images.get(name, b""), "path": None})
            columns["timestamp"].append(k / fps)
            columns["frame_index"].append(k)
            columns["episode_index"].append(episode)
            columns["index"].append(row)
            columns["task_index"].append(TASKS[info["target"]])
            columns["sim.control_source"].append(frame.control)
            columns["sim.plunger_mm"].append(frame.plungers)
            columns["sim.tip_pos_m"].append(frame.tip)
            row += 1

    def floats(n: int) -> pa.DataType:
        return pa.list_(pa.float32(), n)

    image = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema(
        [
            ("observation.state", floats(7)),
            ("action", floats(7)),
            ("observation.images.wrist", image),
            ("observation.images.side", image),
            ("timestamp", pa.float32()),
            ("frame_index", pa.int64()),
            ("episode_index", pa.int64()),
            ("index", pa.int64()),
            ("task_index", pa.int64()),
            ("sim.control_source", pa.int64()),
            ("sim.plunger_mm", floats(2)),
            ("sim.tip_pos_m", floats(3)),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns, schema=schema), path)
    return path


# --- scenarios -------------------------------------------------------------------------


def build_rig(cousins: dict[str, Any], layout: Layout, start_deg: list[float], resolution: tuple[int, int] | None, overview: tuple[int, int] | None = None) -> Rig:
    """
    Build the scene for one layout.

    :param cousins: The cousin configuration.
    :param layout: Button placement and build.
    :param start_deg: The arm's first pose.
    :param resolution: Onboard camera (width, height), or None for no cameras.
    :param overview: Fixed review camera (width, height), or None.
    :return: The rig.
    """

    config = scene_config(cousins, layout, start_deg)
    simulation, scene, buttons, robot = build_estop_scene(config)
    if robot is None:
        raise RuntimeError("scene has no robot")
    return Rig(simulation, scene, buttons, robot, config, cousins, resolution, overview)


@antioch.scenario(tags=["buttons", "calibration"])
def button_replay_calibration(run: antioch.ScenarioRun) -> None:
    """
    Check the sim against the real dataset before trusting any cousin.

    The calibrated medoid press poses must put the sim's jaw tip where the URDF
    forward kinematics put it, and replaying real joint trajectories must
    press the asked button in training and validation episodes and miss it in
    episode 87, the dataset's one visible miss.
    """

    cousins, calibration = load_cousins(), load_calibration()
    layout = nominal_layout(cousins, calibration)
    replays = calibration["replays"]
    rig = build_rig(cousins, layout, replays[0]["joint_deg"][0], None)
    antioch.capture_viewport()

    for side in SIDES:
        button = calibration["buttons"][side]
        rig.reset(button["medoid_joint_deg"])
        rig.advance(render=False)
        tip = rig.tip_base()
        error = math.dist(tip, button["medoid_tip_m"])
        angle = quat_angle_deg(rig.gripper_quat(), wxyz_to_xyzw(button["gripper_end_wxyz"]))
        run.add_results({f"fk_{side}_tip_error_mm": round(error * 1000.0, 2), f"fk_{side}_orientation_error_deg": round(angle, 2)})
        run.check(f"sim tip matches URDF FK at the {side} medoid press", error < 0.003, detail=f"{error * 1000.0:.1f} mm")
        run.check(f"sim gripper orientation matches URDF FK at the {side} medoid press", angle < 2.0, detail=f"{angle:.2f} deg")

    stride = 1.0 / calibration["source"]["fps"]
    rows = []
    for replay in replays:
        states = replay["joint_deg"]
        rig.reset(states[0])
        for _ in range(int(0.5 / rig.dt)):
            rig.command_joints_deg(states[0])
            rig.advance(render=False)
        deepest = dict.fromkeys(SIDES, 0.0)
        lowest = (math.inf, [math.nan] * 3)
        total = (len(states) - 1) * stride + 0.5
        for i in range(int(total / rig.dt)):
            t = i * rig.dt
            k = min(int(t / stride), len(states) - 1)
            f = min(1.0, t / stride - k)
            k2 = min(k + 1, len(states) - 1)
            rig.command_joints_deg([a + (b - a) * f for a, b in zip(states[k], states[k2], strict=True)])
            rig.advance(render=False)
            for side, depth in rig.plungers_mm().items():
                deepest[side] = max(deepest[side], depth)
            tip = rig.tip_base()
            if not all(math.isfinite(v) for v in tip):
                run.fail(f"the simulation diverged replaying ep {replay['episode']} at {t:.2f} s")
            if tip[2] < lowest[0]:
                lowest = (tip[2], tip)
        target = replay["target"]
        other = "right" if target == "left" else "left"
        lateral = math.dist(lowest[1][:2], layout.centres[target])
        row = {"episode": replay["episode"], "usage": replay["usage"], "target": target, "target_mm": round(deepest[target], 2), "other_mm": round(deepest[other], 2), "lowest_tip_m": [round(v, 4) for v in lowest[1]], "lateral_from_cap_mm": round(lateral * 1000.0, 1)}
        rows.append(row)
        frame = antioch.capture_viewport()
        if frame is not None:
            import numpy as np

            logger.image(f"replay/ep{replay['episode']}", np.asarray(frame)[:, :, :3])
        if replay["outcome"] == "visible_miss":
            run.check(f"ep {replay['episode']} (real miss) leaves the {target} button up", deepest[target] < 0.5, detail=f"{deepest[target]:.2f} mm, tip {row['lateral_from_cap_mm']} mm from the cap centre")
        else:
            run.check(f"ep {replay['episode']} ({replay['usage']}) presses the {target} button", deepest[target] >= 1.0, detail=f"{deepest[target]:.2f} mm, tip {row['lateral_from_cap_mm']} mm from the cap centre")
            run.check(f"ep {replay['episode']} ({replay['usage']}) leaves the {other} button up", deepest[other] < 0.5, detail=f"{deepest[other]:.2f} mm")
    run.add_results({"replays": rows, "head_top_m": round(layout.head_top_m, 4), "travel_mm": round(layout.travel_m * 1000.0, 2)})


@antioch.scenario(
    tags=["buttons", "cousins"],
    cases=[
        antioch.case({"probe": True, "shard": 0}, id="probe", tags=["probe"]),
        antioch.case(grid={"shard": list(range(10))}, id="shard-{shard}", tags=["shards"]),
    ],
)
def button_failure_cousins(
    run: antioch.ScenarioRun,
    shard: int = antioch.param(0, ge=0, le=99, description="Which layout; episodes shard*episodes onward"),
    episodes: int = antioch.param(10, ge=1, le=50, description="Episodes in this shard"),
    seed: int = antioch.param(601, description="Seeds the failure schedule, layouts and episodes"),
    width: int = antioch.param(1280, ge=0, le=1920, description="Onboard camera width; 0 records no images"),
    height: int = antioch.param(720, ge=0, le=1080, description="Onboard camera height"),
    probe: bool = antioch.param(False, description="One episode of every failure mode instead of the schedule"),
) -> None:
    """
    Roll out one layout's failure episodes with expert corrections and save
    them as a dataset shard.

    Every injected failure must be caught by the supervisor, and every
    correction other than a safe stop must press the asked button to the
    bottom, leave the other one up, and let the asked one spring back.
    """

    import numpy as np

    cousins, calibration = load_cousins(), load_calibration()
    schedule = failure_schedule(cousins, seed)
    if probe:
        modes = list(cousins["failures"])
        first = 1000
    else:
        first = shard * episodes
        modes = [schedule[(first + k) % len(schedule)] for k in range(episodes)]
    layout_rng = np.random.default_rng([seed, shard, 0])
    layout = nominal_layout(cousins, calibration) if probe else sample_layout(cousins, calibration, layout_rng)
    starts = calibration["starts"]
    resolution = (width, height) if width and height else None
    rig = build_rig(cousins, layout, starts[0]["joint_deg"], resolution)
    antioch.capture_viewport()

    recorded = []
    infos = []
    for k, mode in enumerate(modes):
        run.raise_if_cancelled()
        rng = np.random.default_rng([seed, shard, k + 1, int(probe)])
        target = SIDES[(first + k) % 2]
        start = starts[int(rng.integers(len(starts)))]
        frames, info = run_episode(rig, cousins, calibration, layout, mode, target, start, rng, resolution is not None)
        info.update(episode_index=first + k, shard=shard, layout={"centres_m": {s: [round(v, 4) for v in c] for s, c in layout.centres.items()}, "head_top_m": round(layout.head_top_m, 4), "head_diameter_mm": round(layout.head_diameter_in * INCH * 1000.0, 1), "housing_height_in": round(layout.estop["height_in"], 3), "travel_mm": round(layout.travel_m * 1000.0, 2)})
        recorded.append((first + k, frames, info))
        infos.append(info)
        overview = antioch.capture_viewport()
        if overview is not None:
            logger.image(f"episodes/{first + k:03d}_{mode}", np.asarray(overview)[:, :, :3])
        side_frame = next((f.images.get("side") for f in frames if f.control != CONTROL["policy"] and f.images.get("side")), None)
        if side_frame:
            from PIL import Image

            logger.image(f"side_at_takeover/{first + k:03d}_{mode}", np.asarray(Image.open(io.BytesIO(side_frame)).convert("RGB")))
        realised = info["failure_realised"]
        safety = mode == "j4_feedback_loss"
        detail = f"{info['takeover']['reason'] if info['takeover'] else 'none'}; policy deepest {info['policy_deepest_mm']}; expert deepest {info['expert_deepest_mm']}"
        run.check(f"ep {first + k} {mode}: failure caught", realised, detail=detail)
        if realised and not safety:
            run.check(f"ep {first + k} {mode}: expert corrected it", bool(info["corrected"]), detail=detail)

    out = Path("outputs") / f"button_cousins_shard{shard:02d}{'_probe' if probe else ''}"
    shard_path = write_shard(out / "data.parquet", recorded, cousins["simulation"]["record_hz"])
    (out / "episodes.json").write_text(json.dumps(infos, indent=1))
    run.add_artifact(str(shard_path), name="data.parquet", description="Dataset rows: dataset schema plus sim.control_source, sim.plunger_mm, sim.tip_pos_m")
    run.add_artifact(str(out / "episodes.json"), name="episodes.json", description="Per-episode failure, takeover and correction labels")
    run.add_results(
        {
            "episodes": len(infos),
            "failures_realised": sum(i["failure_realised"] for i in infos),
            "corrected": sum(bool(i["corrected"]) for i in infos),
            "frames": sum(i["length"] for i in infos),
            "shard_mb": round(shard_path.stat().st_size / 1e6, 1),
            "by_mode": {i["failure_mode"]: {"reason": i["takeover"]["reason"] if i["takeover"] else None, "corrected": i["corrected"]} for i in infos} if probe else {},
        }
    )


@antioch.scenario(tags=["buttons", "side_by_side"])
def button_failure_side_by_side(
    run: antioch.ScenarioRun,
    seed: int = antioch.param(601, description="Seeds each mode's start pose, spring, lights and failure draw"),
    width: int = antioch.param(640, ge=320, le=1280, description="Overview camera width per panel"),
    height: int = antioch.param(360, ge=180, le=720, description="Overview camera height per panel"),
    modes: str = antioch.param("all", description="Comma-separated failure modes, or all"),
) -> None:
    """
    Every failure mode twice from the same seed: once left to the failing
    policy, once with the scripted teleop takeover, as side-by-side videos.

    The unassisted run must end with the asked e-stop not pressed (or the
    wrong one pressed); the assisted run must end with the asked e-stop
    pressed to the bottom and the other one left up.
    """

    import numpy as np
    import rollout_video

    cousins, calibration = load_cousins(), load_calibration()
    chosen = list(cousins["failures"]) if modes == "all" else [m.strip() for m in modes.split(",")]
    layout = nominal_layout(cousins, calibration)
    starts = calibration["starts"]
    size = (width, height)
    rig = build_rig(cousins, layout, starts[0]["joint_deg"], (320, 180), overview=size)
    antioch.capture_viewport()
    out = Path("outputs") / "side_by_side"
    clips: dict[str, list[np.ndarray]] = {}
    reel: list[np.ndarray] = []
    summary = {}
    for k, mode in enumerate(chosen):
        run.raise_if_cancelled()
        target = SIDES[k % 2]
        start = starts[int(np.random.default_rng([seed, k, 7]).integers(len(starts)))]
        rollouts = {}
        for intervene in (False, True):
            # The same generator state for both, so they are identical up to the takeover.
            rng = np.random.default_rng([seed, k])
            rollouts[intervene] = run_episode(rig, cousins, calibration, layout, mode, target, start, rng, True, intervene=intervene)
        (lf, li), (rf, ri) = rollouts[False], rollouts[True]
        frames = rollout_video.side_by_side(mode, (lf, li), (rf, ri), size, ("unassisted policy", "with scripted teleop takeover"))
        clip = rollout_video.write_mp4(out / f"{k + 1:02d}_{mode}.mp4", frames)
        run.add_artifact(str(clip), name=clip.name, description=f"{mode}: unassisted vs scripted teleop takeover")
        clips[mode] = frames
        reel += rollout_video.title_card([f"{k + 1}/{len(chosen)}  {mode}", li["task"], f"failure: {(li['takeover'] or {}).get('reason')}  →  takeover at frame {(ri['takeover'] or {}).get('frame')}"], (frames[0].shape[1], frames[0].shape[0]), 20) + frames

        travel = li["travel_mm"]
        other = "right" if target == "left" else "left"
        unassisted_failed = li["failure_realised"] and (li["policy_deepest_mm"][target] < cousins["supervisor"]["actuated_fraction"] * travel or li["policy_deepest_mm"][other] > cousins["supervisor"]["wrong_contact_mm"])
        run.check(f"{mode}: unassisted rollout fails", unassisted_failed, detail=f"{(li['takeover'] or {}).get('reason')}; asked {li['policy_deepest_mm'][target]:.1f} mm, other {li['policy_deepest_mm'][other]:.1f} mm of {travel:.1f}")
        run.check(f"{mode}: takeover corrects it", bool(ri["corrected"]), detail=f"takeover {(ri['takeover'] or {}).get('reason')} @ f{(ri['takeover'] or {}).get('frame')}; asked {ri['expert_deepest_mm'][target]:.1f} mm, other {ri['expert_deepest_mm'][other]:.1f} mm")
        summary[mode] = {
            "target": target,
            "detected": (li["takeover"] or {}).get("reason"),
            "takeover_frame": (ri["takeover"] or {}).get("frame"),
            "unassisted_asked_mm": li["policy_deepest_mm"][target],
            "unassisted_other_mm": li["policy_deepest_mm"][other],
            "corrected_asked_mm": ri["expert_deepest_mm"][target],
            "corrected": ri["corrected"],
        }
    reel_path = rollout_video.write_mp4(out / "all_failure_modes_side_by_side.mp4", reel)
    run.add_artifact(str(reel_path), name=reel_path.name, description="All failure modes, unassisted vs scripted teleop takeover")
    sheet = rollout_video.contact_sheet(out / "contact_sheet.jpg", clips)
    run.add_artifact(str(sheet), name=sheet.name, description="Four frames of each side-by-side clip")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    run.add_artifact(str(out / "summary.json"), name="summary.json")
    run.add_results({"modes": len(chosen), "by_mode": summary})
