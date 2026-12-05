# BotBowl B601-RS

Load `b601.usdc` as a single fixed-base PhysX articulation. It includes stock B601-RS geometry through the gripper housing, the moving carriages, integrated SROI-style loop jaws, the compact V1 wrist webcam and the recessed option A rail camera. The USD embeds its meshes and two perspective cameras. The companion `b601.urdf` resolves the bundled STL files relative to itself.

![Compact wrist webcam, option A rail camera and dimensioned jaw meshes](wrist-assembly.png)

From a running Antioch session in the repository root:

```sh
uv run antioch service exec --stream -- python src/preview_b601.py --view arm
uv run antioch service exec --stream -- python src/preview_b601.py --view wrist
uv run antioch service exec --stream -- python src/preview_b601.py --view side
```

### Controls

| Coordinate | Meaning |
| --- | --- |
| `joint1` through `joint6` | Stock revolute joints. URDF limits are in radians. USD angular drive targets are in degrees. |
| `gripper_joint1` | Outward travel per jaw in metres, from 0 to 0.0085. A 0.005 m command gives a 10 mm face gap. |
| `gripper_joint2` | Equal outward travel along the opposite axis. URDF uses mimic and the USD authors a PhysX mimic joint. Drive the first jaw only. |
| `tcp_grasp` | Nominal grasp point 85 mm forward of the mounting datum. `tcp_tip` is 95 mm forward. |

The public jaw meshes approximate the confirmed integrated fingers from dimensions. They include the underside loops, tapered gripping faces and the raised left lip. Collision uses separate convex pieces to preserve the loop openings. Fine screw bores, surface details and the exact lip profile are omitted. The 17 mm maximum gap comes from the CAD sweep. The motor-angle mapping, moving masses and drive gains have not been measured on the installed arm.

### Camera frames

Both camera housings are fixed to the gripper assembly. Opening the jaws moves neither camera. The wrist housing follows the compact Seeed V1 STEP with the curved 28.5 mm radius seat. Its nominal pose aligns the two 22 mm-spaced mounting holes with the top pair in the rear plate. The option A side housing has a relieved front opening. Its CAD lens axis is level and points 32° inward.

The URDF provides `wrist_optical_frame` and `side_optical_frame` with optical +Z forward and +Y down. The USD authors a `Camera` under each with the USD optical convention. Use a 640 × 480 render product for the nominal 4:3 views. The wrist and side horizontal fields of view default to 90° and 110° respectively. Lens position, roll, FOV and distortion need physical calibration for pixel matching. The board and lens meshes are schematic. Camera collision uses housing hulls and camera payload mass is omitted from the USD.

### Sources

- Stock RS links, joints, inertias and meshes come from Seeed's [RS description at 79f01c7](https://github.com/Seeed-Projects/reBot-DevArm/tree/79f01c7056d5f667beba7e838593ea6c299388c5/Rebot_Arm_description/RS). Carriage and slider meshes are registered to the integrated jaw mounting datum.
- The wrist housing is tessellated from Seeed's compact V1 STEP. Clove's option A modifies the same housing with a slide-on rail saddle and a cutback for board access. Both housings use the [Seeed V1 mount](https://github.com/Seeed-Projects/reBot-DevArm/blob/main/hardware/camera-mounts/b601-camera-mounts/V1/UVC32_mount.step). The wrist board and lens use Seeed's [schematic camera meshes](https://github.com/Seeed-Projects/reBot-DevArm/tree/79f01c7056d5f667beba7e838593ea6c299388c5/Rebot_Arm_description/Camera). See the accompanying [hardware licence](licenses/CERN-OHL-W-2.0.txt) and [Apache licence](licenses/Apache-2.0.txt).
- The physical Clove jaw design adapts the work of Zenan Sheng, Linsheng Hou and Zhenghao Fei at Zhejiang University. Their source notes specify internal R&D and data acquisition. This public model uses a dimensioned simulation proxy. [SROI design notes](https://github.com/AgRoboticsResearch/sroi_v2_hardware/blob/cc1b7677ab93dd8354b3c98ddc3f6831f55c59cf/design-notes.md)

To rebuild the USD after editing the URDF or its meshes, run from this directory:

```sh
uv run --no-project --with usd-core --with trimesh --with scipy build_usd.py
```
