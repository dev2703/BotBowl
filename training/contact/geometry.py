import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np


def rotation(axis, angle):
    a = np.asarray(axis)
    skew = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.asarray(angle)[..., None, None]
    return np.eye(3) + np.sin(t) * skew + (1 - np.cos(t)) * (skew @ skew)


def tip(q):
    root = ET.parse(Path(__file__).with_name("b601.urdf")).getroot()
    q = np.deg2rad(np.asarray(q)[..., :6])
    rot = np.broadcast_to(np.eye(3), (*q.shape[:-1], 3, 3))
    xyz = np.zeros(q.shape[:-1] + (3,))
    for i, name in enumerate(
        [f"joint{j + 1}" for j in range(6)]
        + ["j_gripper_end", "sroi_mount_fixed", "sroi_tip_tcp_fixed"]
    ):
        joint = root.find(f"./joint[@name='{name}']")
        origin = joint.find("origin")
        pos, rpy = [np.fromstring(origin.get(k), sep=" ") for k in ("xyz", "rpy")]
        xyz += (rot @ pos[..., None])[..., 0]
        for axis in (2, 1, 0):
            rot = rot @ rotation(np.eye(3)[axis], rpy[axis])
        if i < 6:
            rot = rot @ rotation(
                np.fromstring(joint.find("axis").get("xyz"), sep=" "), q[..., i]
            )
    return 1000 * xyz
