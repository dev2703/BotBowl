"""
Two emergency stops on a table whose top is shaded with a colour gradient,
and the team's B601-RS arm pressing them in turn, configured by
config/estops.yaml.

    antioch service exec -- python src/estop_scene.py
    antioch service exec --stream -- python src/estop_scene.py --seconds 18000
    antioch scenario run estops_press
    antioch scenario run arm_presses_estops

Each e-stop is a two-link articulation: a housing fixed to the world where
it is placed, and a sprung button on a prismatic plunger with the measured
0.9 in stroke. The asset is written as a small USD file and spawned once per
e-stop. Plunger position is 0 fully up and negative when pressed.

The arm presses with its closed jaw tips (``tcp_tip``), tool pointing down.
The tip follows straight segments: hover over a button, push past the
bottom of its stroke, hold, lift, and on to the next. Damped least squares
on the gripper body's world jacobian turns each tip target into joint
targets for the arm's own position drives, so contact force comes from how
far past the bottom the tip is aimed.
"""

from __future__ import annotations

import argparse
import math
import struct
import tempfile
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import antioch

if TYPE_CHECKING:
    import torch  # pyright: ignore[reportMissingImports]
    from isaaclab.assets import Articulation
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "estops.yaml"
INCH = 0.0254

logger = antioch.Logger("estops")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """
    Read the scene configuration.

    :param path: YAML file to read.
    :return: The parsed configuration.
    """

    import yaml

    with path.open() as stream:
        return yaml.safe_load(stream)


def write_estop_usda(estop: dict[str, Any], path: Path) -> Path:
    """
    Write an emergency stop as a two-link articulation.

    The housing is the root link, carrying the articulation root so Isaac
    Lab's ``fix_root_link`` can find it: a chamfered square prism with the yellow
    legend plate on top. The button is a stem and mushroom head on a
    prismatic joint along +z, limited to [-travel, 0], with a spring drive
    holding it up. The head sits ``travel + head_clearance`` above the plate,
    so the joint limit, not the plate, stops it. The base centre is the
    asset's origin; nothing fixes it to the world here, the spawner does.

    :param estop: The ``estop`` section of the configuration.
    :param path: Where to write the ``.usda`` file.
    :return: The path written.
    """

    side = estop["side_in"] * INCH
    height = estop["height_in"] * INCH
    chamfer = estop["chamfer_in"] * INCH
    travel = estop["travel_in"] * INCH
    plate_r = estop["plate_diameter_in"] * INCH / 2.0
    plate_t = estop["plate_thickness_in"] * INCH
    head_r = estop["head_diameter_in"] * INCH / 2.0
    head_t = estop["head_thickness_in"] * INCH
    stem_r = estop["stem_diameter_in"] * INCH / 2.0
    gap = travel + estop["head_clearance_in"] * INCH
    plate_top = height + plate_t

    # Octagon outline: a square with its corners cut, counter-clockwise from +z.
    h, c = side / 2.0, side / 2.0 - chamfer
    outline = [(h, -c), (h, c), (c, h), (-c, h), (-h, c), (-h, -c), (-c, -h), (c, -h)]
    n = len(outline)
    points = [(x, y, 0.0) for x, y in outline] + [(x, y, height) for x, y in outline]
    counts = [4] * n + [n, n]
    indices: list[int] = []
    for j in range(n):
        indices += [j, (j + 1) % n, n + (j + 1) % n, n + j]
    indices += list(reversed(range(n))) + [n + j for j in range(n)]

    def vec(values: tuple[float, ...]) -> str:
        return "(" + ", ".join(f"{v:.6f}" for v in values) + ")"

    def color(key: str) -> str:
        return vec(tuple(estop[key]))

    text = f"""#usda 1.0
(
    defaultPrim = "EStop"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "EStop"
{{
    def Xform "Housing" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsArticulationRootAPI"]
    )
    {{
        float physics:mass = {float(estop["housing_mass_kg"])}

        def Mesh "box" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
        )
        {{
            uniform token physics:approximation = "convexHull"
            uniform token subdivisionScheme = "none"
            uniform token orientation = "rightHanded"
            float3[] extent = [{vec((-h, -h, 0.0))}, {vec((h, h, height))}]
            int[] faceVertexCounts = [{", ".join(map(str, counts))}]
            int[] faceVertexIndices = [{", ".join(map(str, indices))}]
            point3f[] points = [{", ".join(vec(p) for p in points)}]
            color3f[] primvars:displayColor = [{color("housing_color")}]
        }}

        def Cylinder "plate"
        {{
            uniform token axis = "Z"
            double height = {plate_t:.6f}
            double radius = {plate_r:.6f}
            float3[] extent = [{vec((-plate_r, -plate_r, -plate_t / 2.0))}, {vec((plate_r, plate_r, plate_t / 2.0))}]
            double3 xformOp:translate = {vec((0.0, 0.0, height + plate_t / 2.0))}
            uniform token[] xformOpOrder = ["xformOp:translate"]
            color3f[] primvars:displayColor = [{color("plate_color")}]
        }}
    }}

    def Xform "Button" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {{
        float physics:mass = {float(estop["button_mass_kg"])}
        double3 xformOp:translate = {vec((0.0, 0.0, plate_top))}
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Cylinder "stem"
        {{
            uniform token axis = "Z"
            double height = {gap:.6f}
            double radius = {stem_r:.6f}
            float3[] extent = [{vec((-stem_r, -stem_r, -gap / 2.0))}, {vec((stem_r, stem_r, gap / 2.0))}]
            double3 xformOp:translate = {vec((0.0, 0.0, gap / 2.0))}
            uniform token[] xformOpOrder = ["xformOp:translate"]
            color3f[] primvars:displayColor = [{color("head_color")}]
        }}

        def Cylinder "head" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {{
            uniform token axis = "Z"
            double height = {head_t:.6f}
            double radius = {head_r:.6f}
            float3[] extent = [{vec((-head_r, -head_r, -head_t / 2.0))}, {vec((head_r, head_r, head_t / 2.0))}]
            double3 xformOp:translate = {vec((0.0, 0.0, gap + head_t / 2.0))}
            uniform token[] xformOpOrder = ["xformOp:translate"]
            color3f[] primvars:displayColor = [{color("head_color")}]
        }}
    }}

    def PhysicsPrismaticJoint "plunger" (
        prepend apiSchemas = ["PhysicsDriveAPI:linear"]
    )
    {{
        rel physics:body0 = </EStop/Housing>
        rel physics:body1 = </EStop/Button>
        uniform token physics:axis = "Z"
        float physics:lowerLimit = {-travel:.6f}
        float physics:upperLimit = 0
        point3f physics:localPos0 = {vec((0.0, 0.0, plate_top))}
        point3f physics:localPos1 = (0, 0, 0)
        uniform token drive:linear:physics:type = "force"
        float drive:linear:physics:stiffness = {float(estop["spring_stiffness_n_per_m"])}
        float drive:linear:physics:damping = {float(estop["spring_damping_n_s_per_m"])}
        float drive:linear:physics:targetPosition = 0
    }}
}}
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def estop_names(config: dict[str, Any]) -> list[str]:
    """
    Scene names of the emergency stops, in configuration order.

    :param config: The scene configuration.
    :return: The ``name`` of each entry under ``estops``.
    """

    return [entry["name"] for entry in config.get("estops", [])]


def estop_travel_mm(estop: Articulation) -> float:
    """
    How far an emergency stop's button is pressed.

    :param estop: One emergency stop.
    :return: Plunger position in millimetres: 0 fully up, negative pressed.
    """

    return float(estop.data.joint_pos.torch[0][0]) * 1000.0


def write_png(path: Path, width: int, height: int, pixel: Callable[[float, float], tuple[float, ...]]) -> Path:
    """
    Write an 8-bit RGB PNG with the standard library alone.

    :param path: Where to write the image.
    :param width: Width in pixels.
    :param height: Height in pixels.
    :param pixel: RGB 0..1 at (u, v), both 0..1 with v = 0 at the bottom row.
    :return: The path written.
    """

    rows = bytearray()
    for r in range(height):
        rows.append(0)
        v = 1.0 - (r + 0.5) / height
        for c in range(width):
            rows += bytes(max(0, min(255, round(channel * 255.0))) for channel in pixel((c + 0.5) / width, v))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b""))
    return path


def write_table_top_usda(table: dict[str, Any], folder: Path) -> Path:
    """
    Write the table's top surface: one quad with a gradient texture.

    The gradient image is generated beside the USD file. Each texel takes
    the colour of its position along the gradient direction, mapped from the
    first stop at one corner to the last at the opposite corner. The texture
    is read as sRGB, so the configured colours are the colours seen on
    screen, as in a colour picker. Visual only: the slab under it is the
    collider.

    :param table: The ``table`` section of the configuration.
    :param folder: Where to write ``table_top.usda`` and ``table_gradient.png``.
    :return: The USD path written.
    """

    sx, sy = table["size_m"][0], table["size_m"][1]
    stops = [tuple(color) for color in table["gradient_stops"]]
    angle = math.radians(table["gradient_angle_deg"])
    dx, dy = math.cos(angle), math.sin(angle)
    # Project the corners onto the direction so the stops span the whole top.
    reach = abs(dx) * sx / 2.0 + abs(dy) * sy / 2.0

    def color_at(u: float, v: float) -> tuple[float, ...]:
        x, y = (u - 0.5) * sx, (v - 0.5) * sy
        t = min(1.0, max(0.0, ((x * dx + y * dy) / reach + 1.0) / 2.0)) * (len(stops) - 1)
        i = min(int(t), len(stops) - 2)
        f = t - i
        # Smoothstep within each span softens the bands at the stops.
        f = f * f * (3.0 - 2.0 * f)
        return tuple(a + (b - a) * f for a, b in zip(stops[i], stops[i + 1], strict=True))

    folder.mkdir(parents=True, exist_ok=True)
    texels = int(table["gradient_resolution"])
    image = write_png(folder / "table_gradient.png", texels, max(2, round(texels * sy / sx)), color_at)
    hx, hy = sx / 2.0, sy / 2.0

    text = f"""#usda 1.0
(
    defaultPrim = "Top"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "Top"
{{
    def Mesh "surface" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token subdivisionScheme = "none"
        uniform token orientation = "rightHanded"
        float3[] extent = [({-hx:.5f}, {-hy:.5f}, 0), ({hx:.5f}, {hy:.5f}, 0)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [({-hx:.5f}, {-hy:.5f}, 0), ({hx:.5f}, {-hy:.5f}, 0), ({hx:.5f}, {hy:.5f}, 0), ({-hx:.5f}, {hy:.5f}, 0)]
        normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)] (
            interpolation = "vertex"
        )
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (
            interpolation = "vertex"
        )
        rel material:binding = </Top/Looks/Gradient>
    }}

    def Scope "Looks"
    {{
        def Material "Gradient"
        {{
            token outputs:surface.connect = </Top/Looks/Gradient/Surface.outputs:surface>

            def Shader "Surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </Top/Looks/Gradient/Image.outputs:rgb>
                float inputs:roughness = 0.55
                float inputs:metallic = 0
                token outputs:surface
            }}

            def Shader "Image"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @./{image.name}@
                token inputs:sourceColorSpace = "sRGB"
                token inputs:wrapS = "clamp"
                token inputs:wrapT = "clamp"
                float2 inputs:st.connect = </Top/Looks/Gradient/Coords.outputs:result>
                float3 outputs:rgb
            }}

            def Shader "Coords"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }}
        }}
    }}
}}
"""
    path = folder / "table_top.usda"
    path.write_text(text)
    return path


def estop_head_top_z(config: dict[str, Any]) -> float:
    """
    World height of the top of an e-stop's head at rest.

    :param config: The scene configuration.
    :return: Height in metres.
    """

    estop = config["estop"]
    gap = (estop["travel_in"] + estop["head_clearance_in"]) * INCH
    return config["table"]["size_m"][2] + (estop["height_in"] + estop["plate_thickness_in"] + estop["head_thickness_in"]) * INCH + gap


def robot_joint_targets(config: dict[str, Any]) -> dict[str, float]:
    """
    The arm's start pose in simulator units.

    :param config: The scene configuration.
    :return: Joint name to position: radians for revolute joints, metres for the gripper.
    """

    return {name: (value if name.startswith("gripper") else math.radians(value)) for name, value in config["robot"]["joint_pos"].items()}


def anchor_robot_base(robot_prim_path: str, position: tuple[float, float, float], rotation_xyzw: tuple[float, float, float, float]) -> None:
    """
    Pin the arm's base to where it was placed rather than to the world origin.

    The asset fixes base_link with ``joints/world_to_base``, which has no
    body0, so its local frame 0 is the world frame and defaults to the
    origin. Placed anywhere else, the solver would drag the base there.

    :param robot_prim_path: The spawned robot's prim path.
    :param position: The base's world position.
    :param rotation_xyzw: The base's world orientation, XYZW.
    """

    from pxr import Gf, UsdPhysics

    joint = UsdPhysics.FixedJoint.Get(antioch.stage(), f"{robot_prim_path}/joints/world_to_base")
    if not joint:
        raise RuntimeError(f"no world_to_base joint under {robot_prim_path}")
    x, y, z, w = rotation_xyzw
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*position))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(w, x, y, z))


ROBOT_PRIM = "/World/envs/env_0/Robot"


@dataclass
class Segment:
    """
    One straight leg of the tip's path.

    ``end`` is the tip's world position at the end of the leg, reached after
    ``seconds``; ``label`` names what the leg does, such as ``press estop_left``.
    """

    end: tuple[float, float, float]
    seconds: float
    label: str


def press_cycle(config: dict[str, Any]) -> list[Segment]:
    """
    One round of pressing every e-stop in order, starting and ending hovering.

    :param config: The scene configuration.
    :return: The legs of the round, the first arriving over the first button.
    """

    press = config["press"]
    travel = config["estop"]["travel_in"] * INCH
    head = estop_head_top_z(config)
    places = {entry["name"]: entry["xy_m"] for entry in config["estops"]}
    legs: list[Segment] = []
    for name in press["order"]:
        x, y = places[name]
        hover = (x, y, head + press["hover_above_head_m"])
        bottom = (x, y, head - travel - press["overpress_m"])
        legs += [
            Segment(hover, press["move_s"], f"move to {name}"),
            Segment(hover, press["dwell_s"], f"hover {name}"),
            Segment(bottom, press["press_s"], f"press {name}"),
            Segment(bottom, press["hold_s"], f"hold {name}"),
            Segment(hover, press["press_s"], f"release {name}"),
            Segment(hover, press["dwell_s"], f"hover {name}"),
        ]
    return legs


class EStopPresser:
    """
    Drives the arm's jaw tip along the press cycle, tool pointing down.

    Build it once the scene is reset and before stepping: it reads the
    gripper's zero-pose orientation and the tip offset from the stage.
    Call :meth:`apply` before every step with the simulated time.
    """

    def __init__(self, config: dict[str, Any], robot: Articulation, loop: bool = True) -> None:
        import torch  # pyright: ignore[reportMissingImports]
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
        from pxr import Gf, Usd, UsdGeom

        self.robot = robot
        self.loop = loop
        self.cycle = press_cycle(config)
        self.cycle_seconds = sum(leg.seconds for leg in self.cycle)
        body_ids, _ = robot.find_bodies("gripper_end")
        self.body = body_ids[0]
        # Fixed base: the jacobian has no row for the root body.
        self.jacobi_body = self.body - 1
        self.arm_joints, _ = robot.find_joints(["joint[1-6]"], preserve_order=True)
        limits = robot.data.soft_joint_pos_limits.torch[0, self.arm_joints]
        self.lower, self.upper = limits[:, 0], limits[:, 1]
        device = robot.device

        # From the stage as authored (zero pose): the tip in the gripper body's
        # frame, and the gripper body's orientation relative to the arm base.
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        stage = antioch.stage()
        gripper = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{ROBOT_PRIM}/gripper_end"))
        tip = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{ROBOT_PRIM}/gripper_end/sroi_mount_frame/tcp_tip"))
        root = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(ROBOT_PRIM))
        tip_in_gripper = (tip * gripper.GetInverse()).ExtractTranslation()
        zero_rel = (gripper * root.GetInverse()).RemoveScaleShear().ExtractRotationQuat()
        # At zero pose the tool points along the base's +x; a quarter turn about
        # the base's y turns it to point down. Then into the world by the base yaw.
        yaw = math.radians(config["robot"]["yaw_deg"])
        base_rot = Gf.Quatd(math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
        down = Gf.Quatd(math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0)
        want = base_rot * down * Gf.Quatd(zero_rel)
        imaginary = want.GetImaginary()
        self.down_quat = torch.tensor([[imaginary[0], imaginary[1], imaginary[2], want.GetReal()]], device=device)
        self.tip_offset = torch.tensor([[tip_in_gripper[0], tip_in_gripper[1], tip_in_gripper[2]]], device=device)

        self.ik = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls", ik_params={"lambda_val": config["press"]["ik_damping"]}),
            num_envs=1,
            device=device,
        )
        pose = robot.data.body_link_pose_w.torch[:, self.body]
        self.start_quat = pose[:, 3:7].clone()
        self.start_tip = self.tip_position()[0].tolist()

    def tip_position(self) -> torch.Tensor:
        """
        Where the jaw tip is now.

        :return: World position, shape (1, 3).
        """

        from isaaclab.utils.math import quat_apply

        pose = self.robot.data.body_link_pose_w.torch[:, self.body]
        return pose[:, 0:3] + quat_apply(pose[:, 3:7], self.tip_offset)

    def target(self, t: float) -> tuple[tuple[float, float, float], float, str]:
        """
        The tip's target at time t along the plan.

        The first leg starts from where the tip was at the start pose and
        also turns the tool from its start orientation to pointing down.
        Each leg eases in and out.

        :param t: Simulated seconds since the start.
        :return: Target tip position, how far the turn to pointing down has gone (0..1), and the leg's label.
        """

        legs = self.cycle
        start = tuple(self.start_tip)
        if t < legs[0].seconds:
            f = t / legs[0].seconds
            f = f * f * (3.0 - 2.0 * f)
            return tuple(a + (b - a) * f for a, b in zip(start, legs[0].end, strict=True)), f, "from start pose"
        t -= legs[0].seconds
        # After arriving over the first button, repeat the round from its second leg;
        # the first leg of each later round comes from the last button's hover.
        rest = legs[1:] + [legs[0]] if self.loop else legs[1:]
        period = sum(leg.seconds for leg in rest)
        if self.loop:
            t %= period
        elif t >= period:
            return legs[-1].end, 1.0, "done"
        previous = legs[0].end
        for leg in rest:
            if t < leg.seconds:
                f = t / leg.seconds
                f = f * f * (3.0 - 2.0 * f)
                return tuple(a + (b - a) * f for a, b in zip(previous, leg.end, strict=True)), 1.0, leg.label
            t -= leg.seconds
            previous = leg.end
        return previous, 1.0, rest[-1].label

    def apply(self, t: float) -> str:
        """
        Set the arm's joint targets for time t.

        :param t: Simulated seconds since the start.
        :return: The label of the current leg.
        """

        import torch  # pyright: ignore[reportMissingImports]
        from isaaclab.utils.math import quat_apply, quat_slerp

        tip, turned, label = self.target(t)
        quat = self.down_quat if turned >= 1.0 else quat_slerp(self.start_quat[0], self.down_quat[0], turned).unsqueeze(0)
        tip_t = torch.tensor([tip], device=self.robot.device)
        goal = torch.cat((tip_t - quat_apply(quat, self.tip_offset), quat), dim=1)
        self.ik.set_command(goal)
        pose = self.robot.data.body_link_pose_w.torch[:, self.body]
        jacobian = self.robot.data.body_link_jacobian_w.torch[:, self.jacobi_body, :, :][:, :, self.arm_joints]
        joints = self.robot.data.joint_pos.torch[:, self.arm_joints]
        wanted = self.ik.compute(pose[:, 0:3], pose[:, 3:7], jacobian, joints)
        wanted = torch.max(torch.min(wanted, self.upper), self.lower)
        self.robot.set_joint_position_target_index(target=wanted, joint_ids=self.arm_joints)
        return label


def build_estop_scene(config: dict[str, Any]) -> tuple[SimulationContext, InteractiveScene, list[Articulation], Articulation | None]:
    """
    Bring up the table, the emergency stops on it, and the arm, ready to step.

    The arm is left out when the configuration has no ``robot`` section.

    :param config: The scene configuration.
    :return: The simulation context, its scene, the e-stops in configuration order, and the arm or None.
    """

    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.utils import configclass
    from isaaclab_physx.sim.schemas import PhysxArticulationRootPropertiesCfg
    from isaacsim.core.utils.viewports import set_camera_view

    lights = config["lights"]
    table = config["table"]
    table_size = tuple(table["size_m"])
    top_usd = write_table_top_usda(table, Path(tempfile.mkdtemp(prefix="botbowl-")))

    @configclass
    class EStopSceneCfg(InteractiveSceneCfg):
        """
        Ground, lights and the table; the e-stops are added below.
        """

        ground = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=sim_utils.GroundPlaneCfg())
        # Softer than the bowling scene's lights: straight down at full strength the
        # top saturates and the gradient washes out to one cream.
        dome_light = AssetBaseCfg(prim_path="/World/DomeLight", spawn=sim_utils.DomeLightCfg(intensity=lights["dome_intensity"]))
        key_light = AssetBaseCfg(
            prim_path="/World/KeyLight",
            spawn=sim_utils.DistantLightCfg(intensity=lights["key_intensity"]),
            # Tilted 40 degrees off vertical about y, XYZW, so the top is lit at a slant.
            init_state=AssetBaseCfg.InitialStateCfg(rot=(0.0, math.sin(math.radians(20.0)), 0.0, math.cos(math.radians(20.0)))),
        )
        # A collider with no rigid body is static: the e-stops stand on it.
        table_slab = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table/Slab",
            spawn=sim_utils.CuboidCfg(
                size=table_size,
                collision_props=sim_utils.CollisionBaseCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=table["static_friction"], dynamic_friction=table["dynamic_friction"]),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(table["edge_color"]), roughness=0.6),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, table_size[2] / 2.0)),
        )
        # The gradient sits a fraction of a millimetre above the slab so the two never flicker.
        table_top = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table/Top",
            spawn=sim_utils.UsdFileCfg(usd_path=str(top_usd)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, table_size[2] + 0.0002)),
        )

    estop = config["estop"]
    estop_usd = write_estop_usda(estop, Path(tempfile.mkdtemp(prefix="botbowl-")) / "estop.usda")
    estop_spawn = sim_utils.UsdFileCfg(
        usd_path=str(estop_usd),
        # A fixed joint to the world where the housing is spawned; the plunger stays free.
        articulation_props=PhysxArticulationRootPropertiesCfg(fix_root_link=True, enabled_self_collisions=False),
    )
    spring = ImplicitActuatorCfg(joint_names_expr=["plunger"], stiffness=estop["spring_stiffness_n_per_m"], damping=estop["spring_damping_n_s_per_m"])

    scene_cfg = EStopSceneCfg(num_envs=1, env_spacing=2.0)
    for entry in config["estops"]:
        yaw = math.radians(entry.get("yaw_deg", 0.0))
        setattr(
            scene_cfg,
            entry["name"],
            ArticulationCfg(
                prim_path=f"{{ENV_REGEX_NS}}/EStops/{entry['name']}",
                spawn=estop_spawn,
                init_state=ArticulationCfg.InitialStateCfg(
                    pos=(entry["xy_m"][0], entry["xy_m"][1], table_size[2]),
                    rot=(0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)),
                    joint_pos={"plunger": 0.0},
                ),
                actuators={"spring": spring},
            ),
        )

    robot = config.get("robot")
    if robot:
        yaw = math.radians(robot["yaw_deg"])
        robot_pos = (robot["base_xy_m"][0], robot["base_xy_m"][1], table_size[2])
        robot_rot = (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
        scene_cfg.robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(PROJECT_ROOT / robot["usd"]),
                articulation_props=PhysxArticulationRootPropertiesCfg(enabled_self_collisions=robot["self_collisions"]),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=robot_pos, rot=robot_rot, joint_pos=robot_joint_targets(config)),
            actuators={
                # None keeps the asset's drive gains.
                "arm": ImplicitActuatorCfg(joint_names_expr=["joint[1-6]"], stiffness=None, damping=None),
                "gripper": ImplicitActuatorCfg(joint_names_expr=["gripper_joint1"], stiffness=None, damping=None),
                # The second jaw mirrors the first through a PhysX mimic joint; no drive of its own.
                "gripper_mimic": ImplicitActuatorCfg(joint_names_expr=["gripper_joint2"], stiffness=0.0, damping=0.0),
            },
        )

    simulation = SimulationContext(SimulationCfg(dt=1.0 / config["simulation"]["physics_hz"], device=config["simulation"].get("device", "cuda:0")))
    scene = InteractiveScene(scene_cfg)
    if robot:
        anchor_robot_base(ROBOT_PRIM, robot_pos, robot_rot)
    simulation.reset()
    camera = config["camera"]
    set_camera_view(eye=list(camera["eye_m"]), target=list(camera["target_m"]), camera_prim_path="/OmniverseKit_Persp")
    return simulation, scene, [scene[name] for name in estop_names(config)], scene["robot"] if robot else None


def step(simulation: SimulationContext, scene: InteractiveScene, render: bool = True) -> None:
    """
    Advance one physics step and refresh the scene's buffers.

    :param simulation: The running simulation context.
    :param scene: The scene to update.
    :param render: Whether to draw a frame after the step.
    """

    scene.write_data_to_sim()
    simulation.step(render=render)
    scene.update(simulation.get_physics_dt())


@antioch.scenario(tags=["smoke", "estop"])
def estops_press(
    run: antioch.ScenarioRun,
    seconds: float = antioch.param(1.0, ge=0.2, le=10.0, description="Simulated seconds for each of rest, press and release"),
) -> None:
    """
    Press each emergency stop to the bottom and let it go: the housing must
    stay where it was placed, and the button must travel the measured
    stroke, stop there, and spring back fully up.
    """

    import numpy as np
    import torch  # pyright: ignore[reportMissingImports] — the Isaac Lab engine ships torch

    config = load_config()
    # The arm only stands by here; the buttons are driven through their own plungers.
    simulation, scene, estops, _ = build_estop_scene(config)
    travel_mm = config["estop"]["travel_in"] * INCH * 1000.0
    steps = int(round(seconds / simulation.get_physics_dt()))
    # The first capture of a run returns a frame from before the scene was drawn.
    antioch.capture_viewport()

    def hold(target_m: float) -> list[float]:
        for estop in estops:
            estop.set_joint_position_target_index(target=torch.full_like(estop.data.joint_pos.torch[:, [0]], target_m), joint_ids=[0])
        for _ in range(steps):
            step(simulation, scene)
        return [estop_travel_mm(estop) for estop in estops]

    rest = hold(0.0)
    frame = antioch.capture_viewport()
    if frame is not None:
        logger.image("camera/rest", np.asarray(frame)[:, :, :3])
    # A target past the bottom drives the head into the joint limit, like a palm on the button.
    pressed = hold(-2.0 * travel_mm / 1000.0)
    frame = antioch.capture_viewport()
    if frame is not None:
        logger.image("camera/pressed", np.asarray(frame)[:, :, :3])
    released = hold(0.0)

    for entry, estop, r, p, back in zip(config["estops"], estops, rest, pressed, released, strict=True):
        name = entry["name"]
        base = [float(v) for v in estop.data.root_pos_w.torch[0]]
        drift = math.dist(base, (entry["xy_m"][0], entry["xy_m"][1], config["table"]["size_m"][2]))
        run.add_result(f"{name}_base_drift_mm", round(drift * 1000.0, 2))
        run.add_result(f"{name}_rest_mm", round(r, 2))
        run.add_result(f"{name}_pressed_mm", round(p, 2))
        run.add_result(f"{name}_released_mm", round(back, 2))
        run.check(f"{name} housing stayed where it was placed", drift < 0.002, detail=f"base drift {drift * 1000.0:.2f} mm")
        run.check(f"{name} rests fully up", abs(r) < 1.0, detail=f"{r:.2f} mm")
        run.check(f"{name} travels {travel_mm:.1f} mm and stops", abs(p + travel_mm) < 0.5, detail=f"bottomed at {p:.2f} mm")
        run.check(f"{name} springs back up", abs(back) < 1.0, detail=f"{back:.2f} mm after release")


@antioch.scenario(tags=["smoke", "estop", "arm"])
def arm_presses_estops(run: antioch.ScenarioRun) -> None:
    """
    The arm presses every e-stop once with its jaw tips: each button must be
    driven to the bottom of its stroke, spring back when the arm lifts, and
    the housings must not move.
    """

    import numpy as np

    config = load_config()
    simulation, scene, estops, robot = build_estop_scene(config)
    if robot is None:
        raise RuntimeError("config has no robot section")
    presser = EStopPresser(config, robot, loop=False)
    names = estop_names(config)
    travel_mm = config["estop"]["travel_in"] * INCH * 1000.0
    dt = simulation.get_physics_dt()
    render_every = int(config["simulation"]["render_every"])
    antioch.capture_viewport()

    deepest = dict.fromkeys(names, 0.0)
    deepest_other = dict.fromkeys(names, 0.0)
    worst_hover_error = 0.0
    captured: set[str] = set()
    total = presser.cycle_seconds + 1.0
    for index in range(int(round(total / dt))):
        t = index * dt
        label = presser.apply(t)
        step(simulation, scene, render=index % render_every == 0)
        for name, estop in zip(names, estops, strict=True):
            travel = estop_travel_mm(estop)
            if label.endswith(name):
                deepest[name] = min(deepest[name], travel)
            else:
                deepest_other[name] = min(deepest_other[name], travel)
        if label.startswith("hover"):
            goal, _, _ = presser.target(t)
            error = float((presser.tip_position()[0] - presser.robot.data.body_link_pose_w.torch.new_tensor(goal)).norm())
            worst_hover_error = max(worst_hover_error, error)
        if label.startswith("hold") and label not in captured:
            captured.add(label)
            frame = antioch.capture_viewport()
            if frame is not None:
                logger.image(f"camera/{label.replace(' ', '_')}", np.asarray(frame)[:, :, :3])

    run.add_result("worst_hover_tip_error_mm", round(worst_hover_error * 1000.0, 2))
    # The arm's position drives sag a few millimetres under gravity; the hover
    # leaves 25 mm over the head, so within 15 mm still clears it.
    run.check("the tip reached each hover point", worst_hover_error < 0.015, detail=f"worst {worst_hover_error * 1000.0:.1f} mm")
    for entry, estop in zip(config["estops"], estops, strict=True):
        name = entry["name"]
        end = estop_travel_mm(estop)
        base = [float(v) for v in estop.data.root_pos_w.torch[0]]
        drift = math.dist(base, (entry["xy_m"][0], entry["xy_m"][1], config["table"]["size_m"][2]))
        run.add_result(f"{name}_deepest_mm", round(deepest[name], 2))
        run.add_result(f"{name}_end_mm", round(end, 2))
        run.add_result(f"{name}_base_drift_mm", round(drift * 1000.0, 2))
        run.check(f"the arm pressed {name} to the bottom", deepest[name] < -0.97 * travel_mm, detail=f"deepest {deepest[name]:.2f} of -{travel_mm:.2f} mm")
        run.check(f"{name} stayed up while the arm worked elsewhere", deepest_other[name] > -1.0, detail=f"deepest {deepest_other[name]:.2f} mm")
        run.check(f"{name} sprang back after the arm lifted", end > -1.0, detail=f"{end:.2f} mm at the end")
        run.check(f"{name} housing stayed where it was placed", drift < 0.002, detail=f"base drift {drift * 1000.0:.2f} mm")


def main() -> None:
    """
    Build the scene and run the press cycle until the deadline, in real
    time, reporting each press.
    """

    parser = argparse.ArgumentParser(description="Two emergency stops")
    parser.add_argument("--seconds", type=float, default=10.0, help="How long to simulate before exiting")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="Scene configuration YAML")
    parser.add_argument("--write-estop", type=Path, help="Only write the e-stop USD to this path and exit; needs no simulator")
    arguments = parser.parse_args()
    config = load_config(arguments.config)

    if arguments.write_estop:
        print(f"wrote {write_estop_usda(config['estop'], arguments.write_estop)}")
        return

    antioch.start_simulation()
    simulation, scene, estops, robot = build_estop_scene(config)
    presser = EStopPresser(config, robot) if robot is not None else None
    names = estop_names(config)
    dt = simulation.get_physics_dt()
    render_every = int(config["simulation"]["render_every"])

    started = time.monotonic()
    deadline = started + arguments.seconds
    steps = 0
    presses = dict.fromkeys(names, 0)
    deepest = dict.fromkeys(names, 0.0)
    previous = ""
    while time.monotonic() < deadline:
        label = presser.apply(steps * dt) if presser else ""
        step(simulation, scene, render=steps % render_every == 0)
        steps += 1
        for name, estop in zip(names, estops, strict=True):
            deepest[name] = min(deepest[name], estop_travel_mm(estop))
        if label != previous and previous.startswith("hold "):
            name = previous.removeprefix("hold ")
            presses[name] += 1
            print(f"pressed {name} (#{presses[name]}): deepest {deepest[name]:.2f} mm", flush=True)
            deepest[name] = 0.0
        previous = label
        # Keep simulated time from running ahead of the clock, so the stream plays at real speed.
        ahead = started + steps * dt - time.monotonic()
        if ahead > 0:
            time.sleep(ahead)

    for name, estop in zip(estop_names(config), estops, strict=True):
        base = [round(float(v), 4) for v in estop.data.root_pos_w.torch[0]]
        print(f"{name}: base {base}, plunger {estop_travel_mm(estop):.2f} mm")
    print(f"stepped {steps} times over {arguments.seconds:g}s")


if __name__ == "__main__":
    main()
