# Quest 3 teleoperation on Antioch

Record demonstrations by driving the simulated arm with a Meta Quest 3 controller while the simulator runs on an Antioch GPU session. The datasets are Isaac Lab HDF5 files in the format `record_demos.py` writes, so Isaac Lab's replay, Mimic annotation and data generation work on them unchanged.

```text
Quest 3 browser (WebXR page, passthrough)
   │  controller pose + buttons, ~60 msg/s, a few KB/s
   ▼
   │  USB cable (adb reverse)  or  Wi-Fi (tools/lan_relay.py)
   ▼
laptop or Jetson:  antioch service ports --serve   (loopback only)
   │  Antioch route `sim.quest`
   ▼
Antioch session, sim service:  src/teleop/record_quest.py
   ├─ QuestDevice → IK-Rel actions → Isaac Lab env → HDF5 dataset
   └─ Mission Control stream ──► the laptop screen you watch through passthrough
```

## Why not NVIDIA's CloudXR streaming

Isaac Lab 3.0 ships Quest 3 support through Isaac Teleop and CloudXR, which streams stereo video into the headset. That path needs the headset and the simulator on the same local network: about 100–200 Mbps downstream, under 4 ms of jitter, under 1 % packet loss, and a WebRTC media connection the headset can reach directly. NVIDIA's network guide warns against VPNs and tunnelled connections. Antioch sessions have no public IP and reach your machine through a forwarded tunnel, so that path is not supported here. This setup sends only controller data through the tunnel, which tolerates internet latency, and you watch the robot through Mission Control's stream.

## One-time setup

Do this at home, before the venue. First install the project on the laptop (or the Jetson): clone the repository, `uv sync`, `uv run antioch auth login`.

`antioch service ports` only listens on loopback addresses: it refuses `0.0.0.0` or a LAN IP. So the Quest reaches the forward in one of two ways.

**USB cable (recommended at a venue).** This doesn't depend on the venue's Wi-Fi and needs no browser flag, because `localhost` counts as a secure origin.

1. Enable developer mode on the Quest. This needs a Meta developer account, set up through the Horizon phone app.
2. Install `adb` on the laptop, from Android platform-tools or Meta Quest Developer Hub.
3. Bind the route to the port the headset will use. The binding is stored for this checkout.
   ```bash
   uv run antioch service ports --bind sim.quest=127.0.0.1:8765
   ```

**Wi-Fi.**

1. Put the Quest and the laptop on the same network. Venue and campus Wi-Fi often block device-to-device traffic, so bring a small router.
2. WebXR needs a secure origin. In the Quest browser, open `chrome://flags`, enable **Insecure origins treated as secure**, add `http://<laptop-ip>:8765`, then relaunch the browser.
3. Allow inbound TCP 8765 once, from an administrator PowerShell (Windows only):
   ```powershell
   New-NetFirewallRule -DisplayName "BotBowl Quest relay" -Direction Inbound -Protocol TCP -LocalPort 8765 -Action Allow -Profile Private
   ```
4. Bind the route to a second loopback port. `tools/lan_relay.py` then listens on the network at 8765 and passes traffic to it.
   ```bash
   uv run antioch service ports --bind sim.quest=127.0.0.1:8766
   ```

**Dry run (no GPU needed).** Run `uv run python src/teleop/quest_server.py`, open its page on the Quest (`http://<laptop-ip>:8765`, or `http://localhost:8765` after `adb reverse tcp:8765 tcp:8765`), and check that the terminal prints your controller moving. Stop it before a real session, because it uses port 8765.

## Recording session

Run these from the repository root.

```bash
# 1. Start compute. A new session is needed after any antioch.yaml change.
#    --idle-timeout keeps it from shutting down during breaks; the default is 15 idle minutes.
uv run antioch session new --idle-timeout 2h

# 2. Terminal A: start the recorder and stream the viewport to Mission Control
uv run antioch service exec --stream -- python src/teleop/record_quest.py \
    --task Isaac-Stack-Cube-Franka-IK-Rel-v0 \
    --dataset_file datasets/quest/franka_stack.hdf5 --export_failed

# 3. Terminal B: forward the Quest port to this machine (keep it running)
uv run antioch service ports --serve

# 4. USB:   adb reverse tcp:8765 tcp:8765       (again after every replug)
#    Wi-Fi: uv run python tools/lan_relay.py    (terminal C, keep it running; it prints the URL)
```

5. Open the session's stream in Mission Control on the laptop.
6. On the Quest, open `http://localhost:8765` (USB) or `http://<laptop-ip>:8765` (Wi-Fi), then press **Enter passthrough**. You can see the laptop screen through the headset, with a small status panel below your view.
7. Teleoperate with the right controller:

| Control | Action |
|---|---|
| **A** | Start or pause recording. The recorder starts paused. |
| **Grip** (hold) | Clutch: the gripper follows your hand. Release it to move your hand without moving the arm. |
| **Trigger** | Close the gripper while pulled. |
| **B** | Discard this attempt and reset the scene. With `--export_failed` it is saved to `<name>_failed.hdf5`. |

Face the screen when you squeeze. Pushing your hand toward the screen moves the gripper away from the camera, right moves it right, and up moves it up. Wrist rotation maps one-to-one. A demo ends and saves automatically when the task's success condition holds for `--num_success_steps` steps. The controller buzzes on start, pause, success and reset.

8. Stop the recorder with **Ctrl+C** in terminal A. It finishes the current step, writes `*.session.json` and closes the dataset. If terminal A is gone, the recorder can keep running on the session. Stop it from any terminal:
   ```bash
   uv run antioch service exec -- pkill -INT -f '^python src/teleop/record_quest.py'
   ```
9. Download the data, then release the session:
   ```bash
   uv run antioch service cp sim:/workspace/project/datasets/quest/franka_stack.hdf5 ./datasets/quest/franka_stack.hdf5
   uv run antioch service cp sim:/workspace/project/datasets/quest/franka_stack.session.json ./datasets/quest/franka_stack.session.json
   uv run antioch session release
   ```
   `*.session.json` records successful and failed attempts, and whether failed ones were saved. An attempt fails when you press B or when the task ends it itself, for example a cube falling off the table. The recorder never overwrites an existing dataset; if the file already exists it adds a timestamp to the new file's name. `datasets/` is git-ignored.

Useful flags for `record_quest.py`:

| Flag | Purpose |
|---|---|
| `--num_demos N` | Stop after N successful demos. |
| `--motion_scale 0.5` | Finer control: the robot moves half as far as your hand. |
| `--hand left` | Use the left controller. Also open the page with `?hand=left`. |
| `--camera_eye X Y Z --camera_target X Y Z` | Move the streamed camera. Controls stay relative to it. |
| `--register my_pkg.tasks` | Import a module that registers extra tasks, such as the B601 ones. |
| `--step_hz 20` | Environment steps per second. The default is real time, `1 / step_dt`, which is 20 for the Franka stack task. |
| `--device cuda:0` | Simulate on the GPU pipeline. The default is `cpu`, which is faster for a single environment (see below). |

## Rewind a failure and record a correction

Start the Quest recorder with recovery enabled and connect through the same Quest port. Keep the Mission Control stream visible through passthrough.

```bash
uv run antioch service exec --stream -- python src/teleop/record_quest.py \
    --task Isaac-Stack-Cube-Franka-IK-Rel-v0 \
    --dataset_file datasets/quest/franka_stack.hdf5 --episode_recovery
```

1. Press **A** to record. A task termination, such as a cube falling, saves the failed attempt and opens review about one simulated second before the failure. Press **B** during an attempt to mark a failure yourself.
2. Tilt the **thumbstick left or right** to select a restart point. The display shows the selected frame and its elapsed time, and Mission Control shows the scene at that frame. Use **up or down** to switch between failures. While the recorder is idle, click the stick to reopen the latest failure. Outside XR, drag the timeline or enter a frame number.
3. Press **A**, or click **Restart & rerecord here** on the page, to restart at the selected frame. With a tracked Quest controller, recording starts immediately. If tracking is unavailable, press **A** after it returns. Release and re-grip to clutch, and match the trigger to the displayed gripper state before changing it. Press **B** in review to exit without restarting.
4. Finish the task. A successful correction saves to the regular demonstration dataset. The original attempt stays in `<dataset>_failed.hdf5`. Download `<dataset>.corrections.jsonl` alongside the datasets to link each completed correction to its source episode and frame. Frame 0 is the initial scene, and frame N is the scene after N actions.

Pass `--recovery_source datasets/quest/earlier_failed.hdf5` to open a previous recording from the same task. It also enables recovery. Keep the original dataset with the correction files so the source filenames in the lineage file remain resolvable.

Recovery restores the recorded articulation and rigid-body positions and velocities. Isaac Lab starts a fresh episode at the checkpoint, so task counters and contact history start fresh. Task terminations and operator marks are the failure signals for this workflow.

## Performance

These numbers come from an rtx-pro-6000 session in us-central, measured from Australia. Each `env.step` covers 5 physics steps of 10 ms, so real time is 20 steps per second.

| Setup | `env.step` | Steps/s possible |
|---|---|---|
| GPU pipeline (`cuda:0`), stream on | 88 ms | 11 |
| GPU pipeline, no stream | 52 ms | 19 |
| CPU (`cpu`), no stream | 29 ms | 34 |
| CPU, stream on (the default) | 33–43 ms | 23–30 |

With one environment, the GPU pipeline spends its time on per-call overhead: physics, the IK term reading Jacobians, and writes to the simulator, each repeated five times per step. Isaac Lab's own `record_demos.py` examples use `--device cpu` for the same reason. To profile a new task, such as the B601 one, run `tools/profile_env_step.py` on the session. It prints the time per step of each part of `env.step`.

The controller link adds about 200 ms round trip from Australia to us-central, with occasional spikes to about 550 ms. It carries 60 messages a second without queueing. Because the gripper target follows your hand's absolute pose, lag delays the motion but never makes it drift or overshoot.

## Checks without the headset or without the simulator

```bash
# Simulator running, no headset: drive the arm with a scripted controller through the forwarded port
uv run antioch service ports --serve   # in another terminal, with either binding above
uv run python tools/fake_quest.py --url ws://127.0.0.1:8765/ws   # USB binding; for Wi-Fi use the relay's LAN URL

# Headset, no simulator: serve the page from the laptop and print what the controller sends
uv run python src/teleop/quest_server.py --port 8765

# Pose-mapping unit tests
uv run --with pytest pytest tests/test_quest_math.py
```

Use the second check at home to confirm the Quest browser setup before the venue.

## Using the Jetson as the relay

The Jetson can't run the simulator. Isaac Teleop and Isaac Sim need an x86 machine with an RTX GPU. The Jetson can be the always-on relay next to the headset: install `uv`, clone this repository, run `uv sync`, `uv run antioch auth login`, then the same `service ports --bind` and `--serve` commands with the Wi-Fi route, running `tools/lan_relay.py` on the Jetson. The relay uses only the standard library. This has not been tested on aarch64 yet. If `uv sync` fails there, use the laptop.

## Editing code on Windows: push changes yourself

With `antioch-sim` 0.6.21 on Windows, source sync never sends a file you edited after it was created. It prints `not syncing … while they keep changing; they sync once they settle`, and they never settle. `antioch service cp` fails on the same files with `A local file changed while it was copied`. Only the snapshot taken by `antioch session new` reaches the session. On macOS and Linux, sync works normally.

The cause is in the SDK. It compares a stamp built from `os.lstat()` with one from `os.fstat()`, and on Windows their `st_ctime` differ: one is the creation time and the other is the last metadata change. Until Antioch fixes it, push edits with:

```bash
uv run python tools/push_to_session.py                 # every file git sees as modified or new
uv run python tools/push_to_session.py src/teleop      # only these paths
```

It sends a tarball through `antioch service exec` and compares checksums afterwards. Push before each `service exec` run, or the session runs the old code.

## Plugging in the B601 environment

`record_quest.py` works with any manager-based task whose actions are:

- an arm term named `arm_action` (or pass `--arm_term`), a `DifferentialInverseKinematicsActionCfg` with `use_relative_mode=True` (6 numbers);
- a binary gripper term (1 number: +1 open, −1 closed).

It needs a `success` termination term to save demos. These are the same requirements as Isaac Lab's IK-Rel stack tasks, and they are what Isaac Lab Mimic expects. Register the task from an importable module and pass it with `--register`. Consider setting `workspace_min` and `workspace_max` on `QuestDeviceCfg` for the B601's reach, so the target can't wind up far outside where the arm can go.
