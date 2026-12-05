"""
A tabletop bowling scene: a table, a formation of lathe-turned pins and the
team's B601-RS arm, configured by config/bowling_scene.yaml.

    antioch service exec -- python src/bowling_scene.py
    antioch service exec --stream -- python src/bowling_scene.py --seconds 600
    antioch scenario run pins_stand
    python src/bowling_scene.py --write-pin assets/pin.usda   # local, no simulator

Frame: the table is centred on the world origin, its top at the table's
height. The arm stands at the bowler's end (-x) facing +x, so the front row
of pins has the smaller x. Each pin's origin is the centre of its base.

The pin is a surface of revolution built from the measured base diameter,
belly and neck circumferences and height, written as a small USD file with
its rigid body, mass and collider authored, then spawned once per pin.
"""

from __future__ import annotations

import argparse
import math
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import antioch

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "bowling_scene.yaml"
INCH = 0.0254

logger = antioch.Logger("bowling")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """
    Read the scene configuration.

    :param path: YAML file to read.
    :return: The parsed configuration.
    """

    import yaml

    with path.open() as stream:
        return yaml.safe_load(stream)


@dataclass(frozen=True)
class PinProfile:
    """
    A pin's outline in metres: radius as a function of height from the base.
    """

    height: float
    base_radius: float
    belly_radius: float
    belly_z: float
    neck_radius: float
    neck_z: float
    head_radius: float
    head_z: float

    @classmethod
    def from_config(cls, pin: dict[str, Any]) -> PinProfile:
        """
        Convert the measured pin into a profile.

        :param pin: The ``pin`` section of the configuration.
        :return: The profile in metres.
        """

        height = pin["height_in"] * INCH
        neck_radius = pin["neck_circumference_in"] * INCH / (2.0 * math.pi)
        return cls(
            height=height,
            base_radius=pin["base_diameter_in"] * INCH / 2.0,
            belly_radius=pin["belly_circumference_in"] * INCH / (2.0 * math.pi),
            belly_z=pin["belly_height_fraction"] * height,
            neck_radius=neck_radius,
            neck_z=pin["neck_height_fraction"] * height,
            head_radius=neck_radius * pin["head_to_neck_ratio"],
            head_z=pin["head_height_fraction"] * height,
        )

    def radius(self, z: float) -> float:
        """
        Radius of the pin at height z.

        Between the base, belly, neck and head the outline eases with a
        cosine, so the belly and head are rounded maxima and the neck a
        rounded minimum. Above the head it closes as a quarter ellipse.

        :param z: Height from the base, in metres.
        :return: Radius in metres; 0 at the very top.
        """

        anchors = [(0.0, self.base_radius), (self.belly_z, self.belly_radius), (self.neck_z, self.neck_radius), (self.head_z, self.head_radius)]
        if z >= self.head_z:
            t = min(1.0, (z - self.head_z) / (self.height - self.head_z))
            return self.head_radius * math.sqrt(max(0.0, 1.0 - t * t))
        for (z0, r0), (z1, r1) in zip(anchors, anchors[1:], strict=False):
            if z <= z1:
                t = (z - z0) / (z1 - z0)
                return r0 + (r1 - r0) * (1.0 - math.cos(math.pi * t)) / 2.0
        raise AssertionError("unreachable")


def pin_mesh(pin: dict[str, Any]) -> tuple[list[tuple[float, float, float]], list[int], list[int], list[tuple[float, float, float]]]:
    """
    Revolve the pin's profile into a closed triangle-and-quad mesh.

    Rings are placed at even heights plus every stripe edge, so the stripes
    are crisp per-face colours. Faces wind counter-clockwise seen from
    outside.

    :param pin: The ``pin`` section of the configuration.
    :return: Points, face vertex counts, face vertex indices, and one colour per face.
    """

    profile = PinProfile.from_config(pin)
    segments = int(pin["segments"])
    stripes = [(a * profile.height, b * profile.height) for a, b in pin.get("stripes", [])]
    body, stripe = tuple(pin["color"]), tuple(pin["stripe_color"])

    # Stop the side rings just short of the crown and close with an apex.
    top_ring_z = profile.height * 0.995
    heights = {round(profile.height * i / 80.0, 9) for i in range(80)} | {round(z, 9) for pair in stripes for z in pair}
    heights = sorted(z for z in heights if z <= top_ring_z) + [top_ring_z]

    points: list[tuple[float, float, float]] = []
    for z in heights:
        r = profile.radius(z)
        for j in range(segments):
            theta = 2.0 * math.pi * j / segments
            points.append((r * math.cos(theta), r * math.sin(theta), z))
    bottom_centre = len(points)
    points.append((0.0, 0.0, 0.0))
    apex = len(points)
    points.append((0.0, 0.0, profile.height))

    def ring(i: int, j: int) -> int:
        return i * segments + j % segments

    counts: list[int] = []
    indices: list[int] = []
    colors: list[tuple[float, float, float]] = []
    for i in range(len(heights) - 1):
        middle = (heights[i] + heights[i + 1]) / 2.0
        color = stripe if any(a <= middle <= b for a, b in stripes) else body
        for j in range(segments):
            counts.append(4)
            indices += [ring(i, j), ring(i, j + 1), ring(i + 1, j + 1), ring(i + 1, j)]
            colors.append(color)
    for j in range(segments):
        counts.append(3)
        indices += [bottom_centre, ring(0, j + 1), ring(0, j)]
        colors.append(body)
    last = len(heights) - 1
    for j in range(segments):
        counts.append(3)
        indices += [ring(last, j), ring(last, j + 1), apex]
        colors.append(body)
    return points, counts, indices, colors


def write_pin_usda(pin: dict[str, Any], path: Path) -> Path:
    """
    Write the pin as a USD rigid body with mass and a mesh collider.

    Plain text, so this runs without pxr. Isaac Lab's spawner then adjusts
    the authored rigid body, mass and collision schemas.

    :param pin: The ``pin`` section of the configuration.
    :param path: Where to write the ``.usda`` file.
    :return: The path written.
    """

    points, counts, indices, colors = pin_mesh(pin)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]

    def vectors(values: list[tuple[float, float, float]]) -> str:
        return ", ".join(f"({x:.6f}, {y:.6f}, {z:.6f})" for x, y, z in values)

    text = f"""#usda 1.0
(
    defaultPrim = "Pin"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "Pin" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    float physics:mass = {float(pin["mass_kg"])}

    def Mesh "geom" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {{
        uniform token physics:approximation = "{pin["collision_approximation"]}"
        uniform token subdivisionScheme = "none"
        uniform token orientation = "rightHanded"
        float3[] extent = [({min(xs):.6f}, {min(ys):.6f}, {min(zs):.6f}), ({max(xs):.6f}, {max(ys):.6f}, {max(zs):.6f})]
        int[] faceVertexCounts = [{", ".join(map(str, counts))}]
        int[] faceVertexIndices = [{", ".join(map(str, indices))}]
        point3f[] points = [{vectors(points)}]
        color3f[] primvars:displayColor = [{vectors(colors)}] (
            interpolation = "uniform"
        )
    }}
}}
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def pin_layout(config: dict[str, Any]) -> list[tuple[float, float, float]]:
    """
    Base-centre positions of every pin, front row first, each row left to right.

    Each row is centred on y = 0, and each row behind is set back by the
    height of an equilateral triangle, so a row one pin shorter than the one
    in front sits in its gaps with every neighbour one spacing away.

    :param config: The scene configuration.
    :return: World (x, y, z) of each pin's base centre, on the table top.
    """

    layout = config["layout"]
    spacing = layout["spacing_in"] * INCH
    row_gap = spacing * math.sqrt(3.0) / 2.0
    z = config["table"]["size_m"][2]
    positions = []
    for row, count in enumerate(layout["rows"]):
        x = layout["front_row_x_m"] + row * row_gap
        positions += [(x, (j - (count - 1) / 2.0) * spacing, z) for j in range(count)]
    return positions


def pin_names(config: dict[str, Any]) -> list[str]:
    """
    Scene names of the pins, in layout order.

    :param config: The scene configuration.
    :return: ``pin_0`` and on.
    """

    return [f"pin_{index}" for index in range(sum(config["layout"]["rows"]))]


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


def build_bowling_scene(config: dict[str, Any]) -> tuple[SimulationContext, InteractiveScene, list[RigidObject], Articulation]:
    """
    Bring up the table, pins and arm on a ground plane, ready to step.

    Isaac Lab imports stay inside the body so this file is importable on a
    laptop with no simulator.

    :param config: The scene configuration.
    :return: The simulation context, its scene, the pins in layout order, and the arm.
    """

    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.utils import configclass
    from isaaclab_physx.sim.schemas import PhysxArticulationRootPropertiesCfg
    from isaacsim.core.utils.viewports import set_camera_view

    table = config["table"]
    robot = config["robot"]
    pin = config["pin"]
    table_size = tuple(table["size_m"])

    @configclass
    class BowlingSceneCfg(InteractiveSceneCfg):
        """
        Ground, lights and a static table; the pins are added below.
        """

        ground = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=sim_utils.GroundPlaneCfg())
        dome_light = AssetBaseCfg(prim_path="/World/DomeLight", spawn=sim_utils.DomeLightCfg(intensity=600.0))
        key_light = AssetBaseCfg(prim_path="/World/KeyLight", spawn=sim_utils.DistantLightCfg(intensity=1500.0))
        # A collider with no rigid body is static: pins rest on it, nothing moves it.
        table_top = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            spawn=sim_utils.CuboidCfg(
                size=table_size,
                collision_props=sim_utils.CollisionBaseCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=table["static_friction"], dynamic_friction=table["dynamic_friction"]),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(table["color"]), roughness=0.6),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, table_size[2] / 2.0)),
        )

    pin_usd = write_pin_usda(pin, Path(tempfile.mkdtemp(prefix="botbowl-")) / "pin.usda")
    # No visual material: the mesh's per-face displayColor draws the body and stripes.
    pin_spawn = sim_utils.UsdFileCfg(
        usd_path=str(pin_usd),
        rigid_props=sim_utils.RigidBodyBaseCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=pin["mass_kg"]),
        collision_props=sim_utils.CollisionBaseCfg(),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=pin["static_friction"], dynamic_friction=pin["dynamic_friction"], restitution=pin["restitution"]
        ),
    )

    scene_cfg = BowlingSceneCfg(num_envs=1, env_spacing=3.0)
    for name, position in zip(pin_names(config), pin_layout(config), strict=True):
        setattr(
            scene_cfg,
            name,
            RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Pins/{name}", spawn=pin_spawn, init_state=RigidObjectCfg.InitialStateCfg(pos=position)),
        )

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

    simulation = SimulationContext(SimulationCfg(dt=1.0 / config["simulation"]["physics_hz"]))
    scene = InteractiveScene(scene_cfg)
    anchor_robot_base("/World/envs/env_0/Robot", robot_pos, robot_rot)
    simulation.reset()
    camera = config["camera"]
    set_camera_view(eye=list(camera["eye_m"]), target=list(camera["target_m"]), camera_prim_path="/OmniverseKit_Persp")
    return simulation, scene, [scene[name] for name in pin_names(config)], scene["robot"]


def step(simulation: SimulationContext, scene: InteractiveScene) -> None:
    """
    Advance one physics step and refresh the scene's buffers.

    :param simulation: The running simulation context.
    :param scene: The scene to update.
    """

    scene.write_data_to_sim()
    simulation.step()
    scene.update(simulation.get_physics_dt())


def pin_tilt_deg(pin: RigidObject) -> float:
    """
    Angle between a pin's axis and world up, in degrees.

    Quaternions are XYZW in Isaac Lab 3. The z component of the body's
    rotated z axis is 1 - 2(x^2 + y^2).

    :param pin: One pin.
    :return: Tilt from upright; 0 is standing straight, 90 is lying down.
    """

    x, y, _, _ = (float(value) for value in pin.data.root_quat_w.torch[0])
    up = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    return math.degrees(math.acos(up))


def arm_pose_error_deg(robot: Articulation, config: dict[str, Any]) -> float:
    """
    Largest gap between the arm's revolute joints and their start pose.

    :param robot: The arm.
    :param config: The scene configuration.
    :return: Largest absolute error, in degrees, over the revolute joints in the start pose.
    """

    positions = robot.data.joint_pos.torch[0]
    targets = robot_joint_targets(config)
    errors = [abs(float(positions[robot.joint_names.index(name)]) - target) for name, target in targets.items() if not name.startswith("gripper")]
    return math.degrees(max(errors))


@antioch.scenario(tags=["smoke", "bowling"])
def pins_stand(run: antioch.ScenarioRun, seconds: float = antioch.param(2.0, ge=0.1, le=30.0, description="Simulated seconds to let the pins settle")) -> None:
    """
    Set up the table, pins and arm; verify every pin stays standing where it
    was placed and the arm holds its start pose on its spot.
    """

    import numpy as np

    config = load_config()
    simulation, scene, pins, robot = build_bowling_scene(config)
    # The first capture of a run returns a frame from before the scene was drawn.
    antioch.capture_viewport()

    for _ in range(int(round(seconds / simulation.get_physics_dt()))):
        step(simulation, scene)

    frame = antioch.capture_viewport()
    if frame is not None:
        logger.image("camera/rgb", np.asarray(frame)[:, :, :3])

    worst_tilt = 0.0
    worst_drift = 0.0
    for name, pin, placed in zip(pin_names(config), pins, pin_layout(config), strict=True):
        position = [float(value) for value in pin.data.root_pos_w.torch[0]]
        drift = math.dist(position, placed)
        tilt = pin_tilt_deg(pin)
        worst_tilt = max(worst_tilt, tilt)
        worst_drift = max(worst_drift, drift)
        run.add_result(f"{name}_tilt_deg", round(tilt, 3))
        run.add_result(f"{name}_drift_mm", round(drift * 1000.0, 2))

    pose_error = arm_pose_error_deg(robot, config)
    base = [float(value) for value in robot.data.root_pos_w.torch[0]]
    base_placed = (*config["robot"]["base_xy_m"], config["table"]["size_m"][2])
    base_drift = math.dist(base, base_placed)
    run.add_result("arm_pose_error_deg", round(pose_error, 3))
    run.add_result("arm_base_drift_mm", round(base_drift * 1000.0, 2))
    run.add_result("review_frame", frame is not None)
    run.check("the arm held its start pose", pose_error < 2.0, detail=f"largest revolute joint error {pose_error:.2f} deg")
    run.check("the arm base stayed where it was placed", base_drift < 0.005, detail=f"base drift {base_drift * 1000.0:.1f} mm")
    run.check("every pin stayed upright", worst_tilt < 5.0, detail=f"worst tilt {worst_tilt:.2f} deg")
    run.check("every pin stayed on its spot", worst_drift < 0.01, detail=f"worst drift {worst_drift * 1000.0:.1f} mm")


def main() -> None:
    """
    Build the scene and step it until the deadline, reporting pin state.
    """

    parser = argparse.ArgumentParser(description="Table with a formation of bowling pins")
    parser.add_argument("--seconds", type=float, default=10.0, help="How long to simulate before exiting")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="Scene configuration YAML")
    parser.add_argument("--write-pin", type=Path, help="Only write the pin USD to this path and exit; needs no simulator")
    arguments = parser.parse_args()
    config = load_config(arguments.config)

    if arguments.write_pin:
        print(f"wrote {write_pin_usda(config['pin'], arguments.write_pin)}")
        return

    antioch.start_simulation()
    simulation, scene, pins, robot = build_bowling_scene(config)
    print(f"arm joints: {robot.joint_names}")

    deadline = time.monotonic() + arguments.seconds
    steps = 0
    while time.monotonic() < deadline:
        step(simulation, scene)
        steps += 1

    for name, pin in zip(pin_names(config), pins, strict=True):
        position = [round(float(value), 4) for value in pin.data.root_pos_w.torch[0]]
        print(f"{name}: position {position}, tilt {pin_tilt_deg(pin):.2f} deg")
    base = [round(float(value), 4) for value in robot.data.root_pos_w.torch[0]]
    print(f"arm base {base}, pose error {arm_pose_error_deg(robot, config):.2f} deg")
    print(f"stepped {steps} times over {arguments.seconds:g}s")


if __name__ == "__main__":
    main()
