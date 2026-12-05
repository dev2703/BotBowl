"""Rebuild the self-contained PhysX asset from this B601 URDF.

Run with: uv run --no-project --with usd-core --with trimesh --with scipy build_usd.py
"""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt
from scipy.spatial.transform import Rotation
import trimesh


def pose(origin):
    transform = np.eye(4)
    if origin is not None:
        transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    return transform


def quat(rotation):
    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    return Gf.Quatf(w, x, y, z)


def set_pose(schema, transform):
    schema.AddTranslateOp().Set(Gf.Vec3d(*transform[:3, 3]))
    schema.AddOrientOp().Set(quat(transform[:3, :3]))


def add_mass(prim, inertial):
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(float(inertial.find("mass").get("value")))
    origin = pose(inertial.find("origin"))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*origin[:3, 3]))
    t = inertial.find("inertia")
    tensor = np.array([[float(t.get("i" + "".join(sorted((i, j))))) for j in "xyz"] for i in "xyz"])
    moments, axes = np.linalg.eigh(tensor)
    axes[:, 0] *= np.linalg.det(axes)
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments))
    mass.CreatePrincipalAxesAttr(quat(origin[:3, :3] @ axes))


def add_mesh(stage, path, node, folder, palette):
    uri = node.find("geometry/mesh")
    shape = trimesh.load_mesh(folder / uri.get("filename"))
    vertices = shape.vertices * np.fromstring(uri.get("scale", "1 1 1"), sep=" ")
    mesh = UsdGeom.Mesh.Define(stage, path)
    set_pose(mesh, pose(node.find("origin")))
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype("float32")))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(shape.faces), 3, dtype="int32")))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(shape.faces.ravel().astype("int32")))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([Gf.Vec3f(*vertices.min(axis=0)), Gf.Vec3f(*vertices.max(axis=0))])
    if node.tag == "collision":
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        mesh.CreateVisibilityAttr("invisible")
    else:
        color = palette[node.find("material").get("name")]
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*color[:3])])


def add_camera(stage, frame_path, horizontal_fov):
    camera = UsdGeom.Camera.Define(stage, frame_path + "/Camera")
    # ROS optical (+Z forward, +Y down) to USD (-Z forward, +Y up).
    camera.AddRotateXOp().Set(180)
    camera.CreateHorizontalApertureAttr(20.0)
    camera.CreateVerticalApertureAttr(15.0)
    camera.CreateFocalLengthAttr(10.0 / math.tan(math.radians(horizontal_fov / 2)))
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.001, 20.0))


def add_joint(stage, joint, owner, child, relative, mimic):
    kind = joint.get("type")
    schema = {"revolute": UsdPhysics.RevoluteJoint, "prismatic": UsdPhysics.PrismaticJoint,
              "fixed": UsdPhysics.FixedJoint}[kind]
    constraint = schema.Define(stage, "/B601/joints/" + joint.get("name"))
    constraint.CreateBody0Rel().SetTargets([owner])
    constraint.CreateBody1Rel().SetTargets([child])
    constraint.CreateLocalPos0Attr(Gf.Vec3f(*relative[:3, 3]))
    frame = np.eye(3)
    if kind != "fixed":
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        index = np.argmax(np.abs(axis))
        assert np.isclose(abs(axis[index]), 1) and np.count_nonzero(axis) == 1
        constraint.CreateAxisAttr("XYZ"[index])
        if axis[index] < 0:
            frame = Rotation.from_rotvec(np.eye(3)[(index + 1) % 3] * math.pi).as_matrix()
        limit = joint.find("limit")
        units = 180 / math.pi if kind == "revolute" else 1
        constraint.CreateLowerLimitAttr(float(limit.get("lower")) * units)
        constraint.CreateUpperLimitAttr(float(limit.get("upper")) * units)
        prim = constraint.GetPrim()
        prim.AddAppliedSchema("PhysxJointAPI")
        prim.CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float, custom=False).Set(
            float(limit.get("velocity")) * units)
        if mimic is None:
            drive = UsdPhysics.DriveAPI.Apply(constraint.GetPrim(), "angular" if kind == "revolute" else "linear")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr((400 if kind == "revolute" else 3000) / units)
            drive.CreateDampingAttr((30 if kind == "revolute" else 15) / units)
            drive.CreateMaxForceAttr(float(limit.get("effort")))
            drive.CreateTargetPositionAttr(0)
        else:
            # PhysX defines q_target + gearing * q_reference + offset = 0.
            # Single-DoF prismatic joints use their implicit axis.
            prim = constraint.GetPrim()
            prim.AddAppliedSchema("PhysxMimicJointAPI:rotX")
            prefix = "physxMimicJoint:rotX:"
            prim.CreateRelationship(prefix + "referenceJoint", custom=False).SetTargets(
                ["/B601/joints/" + mimic.get("joint")])
            prim.CreateAttribute(prefix + "gearing", Sdf.ValueTypeNames.Float, custom=False).Set(
                -float(mimic.get("multiplier", 1)))
            prim.CreateAttribute(prefix + "offset", Sdf.ValueTypeNames.Float, custom=False).Set(
                -float(mimic.get("offset", 0)))
    constraint.CreateLocalRot0Attr(quat(relative[:3, :3] @ frame))
    constraint.CreateLocalRot1Attr(quat(frame))


def build(folder):
    robot = ET.parse(folder / "b601.urdf").getroot()
    stage = Usd.Stage.CreateNew(str(folder / "b601.usdc"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/B601")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    UsdGeom.Scope.Define(stage, "/B601/joints")
    palette = {m.get("name"): np.fromstring(m.find("color").get("rgba"), sep=" ") for m in robot.findall("material")}
    links = {link.get("name"): link for link in robot.findall("link")}
    joints = robot.findall("joint")

    def visit(name, path, world, owner, offset):
        link = links[name]
        for kind in ("visual", "collision"):
            for i, node in enumerate(link.findall(kind)):
                add_mesh(stage, f"{path}/{kind}_{i}", node, folder, palette)
        if name in ("wrist_optical_frame", "side_optical_frame"):
            add_camera(stage, path, 90 if name.startswith("wrist") else 110)
        for joint in joints:
            if joint.find("parent").get("link") != name:
                continue
            child = joint.find("child").get("link")
            local = pose(joint.find("origin"))
            child_world = world @ local
            relative = offset @ local
            inertial = links[child].find("inertial")
            if inertial is None:
                assert joint.get("type") == "fixed", child
                child_path = path + "/" + child
                set_pose(UsdGeom.Xform.Define(stage, child_path), local)
                visit(child, child_path, child_world, owner, relative)
            else:
                child_path = "/B601/" + child
                body = UsdGeom.Xform.Define(stage, child_path)
                set_pose(body, child_world)
                UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                add_mass(body.GetPrim(), inertial)
                add_joint(stage, joint, owner, child_path, relative, joint.find("mimic"))
                visit(child, child_path, child_world, child_path, np.eye(4))

    base = UsdGeom.Xform.Define(stage, "/B601/base_link")
    UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
    add_mass(base.GetPrim(), links["base_link"].find("inertial"))
    anchor = UsdPhysics.FixedJoint.Define(stage, "/B601/joints/world_to_base")
    anchor.CreateBody1Rel().SetTargets([base.GetPath()])
    visit("base_link", str(base.GetPath()), np.eye(4), str(base.GetPath()), np.eye(4))
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    build(Path(__file__).resolve().parent)
