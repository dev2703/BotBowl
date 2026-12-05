# BotBowl local rig handover

**5 December 2026 · B601-RS hackathon rig**

Studio records and labels hand-guided demonstrations. The button-press baseline uses 88 episodes from six source takes. The bowling-pin experiment uses the same capture workflow. [Button dataset and training](training/README.md)

## Which checkout to use

Run Studio from the BotBowl checkout on the rig Mac. The machine-specific recordings stay under its local `data/botbowl/` directory. The public button dataset is pinned in the `datasets/button-press` submodule.

Open [BotBowl Studio](http://127.0.0.1:8765) on the rig Mac. If the server is stopped, run `./studio/launch.command` from this checkout. Use the existing server if it is already running. To check hardware status from Terminal, run `curl -fsS http://127.0.0.1:8765/api/status`.

## What has been verified

- **Arm.** XCAN-USB on `can0` returned all seven RobStride IDs. J1–J3 are RS-06, J4–J7 are RS-00, and J7 is the gripper motor. All seven mechanical zeros were written at the operator-confirmed supported pose with empty, closed jaws. Three independent readback sweeps immediately afterwards were within ±0.007° of zero. Subsequent encoder readings describe the current pose.
- **Cameras.** Both USB cameras delivered 1280 × 720 frames. After the side camera moved USB ports, its ID changed from `0x1410000bda5844` to `0x1100000bda5844`. Studio now defaults to that side ID and wrist ID `0x21200000bda5844`. Both previews delivered JPEG frames after the change. If either camera moves again, use `system_profiler SPCameraDataType` to find its current ID and set `BOTBOWL_WRIST_ID` or `BOTBOWL_SIDE_ID` before launch. Check both views against the mounts. Camera intrinsics and camera-to-robot transforms still need to be measured for scene reconstruction.
- **Software.** The browser workflow was exercised with fixture data through recording, numbering, scrubbing, saving phase markers and labels, reopening them, and reading back both images and all seven angles from an exported MCAP. The installed gravity model was exercised with test motor handles. Takes 005–010 recorded powered, hand-guided button attempts.
- **Encoder checks.** An initial 35-second run returned seven angles and healthy cameras on all 70 status checks. In a later incident, all seven motors missed three independent reads apiece. After restarting Studio, both cameras streamed and all seven motor identity requests were still timing out. Gravity assistance was off and recording was idle.
- **Data and services.** Alloy MCP sign-in succeeded on this Mac. The button dataset is on Hugging Face and the first π0.5 fine-tune launched on a Modal B200. The Alloy mission investigation, Antioch checkpoint validation and Dreamscale inference remain pending.

## Collect and review an episode

1. In **Capture**, check that both views show the task and that all seven angles are updating. Enter a dataset label. Support the arm before switching gravity compensation on or off. Assistance powers the six arm axes and leaves the gripper passive. Closing the server or losing the controlling browser’s heartbeat for ten seconds releases assistance.
2. Click **Record episode** for one attempt and **Finish episode** before resetting the pin. Assistance stays on between takes. Repeat for the desired number of episodes. Each start allocates a new number. There is no batch-count setting.
3. In **Episode library**, select an episode and scrub both views alongside the encoders. Mark the first frame of each phase and save the outcome, failure mode and notes. Use **Export MCAP** for Alloy. For a blind evaluation, export the unlabelled copy before adding the operator’s review.
4. Upload one MCAP per Alloy mission and use the episode number as its title. First ask whether the pin rose with the jaws at the first closure. Verify the returned frame and timestamp against the camera and encoder trace. [Alloy mission upload guide](https://docs.usealloy.ai/docs/agent-platform/getting-started)

Each take lives in `data/botbowl/episode-NNNNNN/`. The CSV contains frame index, elapsed time, encoder and camera timestamps, camera sequence numbers and J1–J7 in degrees to **one decimal place**. The wrist and side JPEGs are named by frame index. `episode.json` holds the dataset label, device IDs, outcome, phase markers and interruption status. Capture targets 20 samples/s. Use the recorded timestamps for alignment. Training code will need an explicit action definition for these hand-guided measurements.

## If encoder feedback drops

The observed error said `parameter 0x7019 not received within 60ms for host_id 0xFD`. This is the motor’s mechanical-position register. The original Studio reader exited after one late reply. The adapter and cameras remained visible, and all seven motors subsequently returned positions on a separate read-only check. The physical cause of the late reply was not established.

The updated reader retries the affected joint within a bounded sweep. It publishes only a complete, fresh seven-joint sample. With torque off it retries failed sweeps automatically. During assistance, an unrecovered timeout stops the control loop, attempts to disable all six powered axes, and reports the failing joint. An active recording is marked interrupted. If Studio reports that torque-off is unconfirmed, support the arm and verify its physical state before restarting.

Studio reads J1 first. A persistent J1 timeout during normal polling can therefore be the first symptom of a shared CAN problem. On startup, Studio probes each motor’s identity individually, lists the IDs still missing and retries with torque off. If all seven are missing, support the arm, check the arm’s power indicator and the CAN cable between XCAN and the arm. The adapter can still appear in macOS with the arm unpowered or the CAN cable disconnected. Watch for seven live angles before enabling gravity assistance. Run the encoder and startup regression checks with mock motor handles from the checkout root.

```sh
"$HOME/b601 RS/.venv/bin/python" studio/test_encoder_recovery.py
```

During the all-motors outage, Studio was the only process found using the PCBUSB library. With Studio stopped, a direct 1 Mbit/s PCBUSB check submitted one read-only position request per motor. The driver accepted the first five requests, returned transmit-queue-full for the last two and counted zero received frames. This reproduces the communication failure independently of Studio. The physical cause is still open. Check the 48 V supply and the common path through the splitter to the arm base. Support the arm and disconnect power before reseating any connector. [Seeed’s B601-RS connection diagram](https://wiki.seeedstudio.com/rebot_b601_rs_getting_started/#mount-and-connect-the-b601-rs-follower-arm)

Later, MotorBridge reported `pcan reconnect failed after 3 attempts`. The Mac still listed XCAN, but the driver returned `PCAN_ERROR_INITIALIZE` on a fresh connection. After the operator moved XCAN onto a new USB hub, the driver opened the channel at 1 Mbit/s and accepted all seven position requests. It counted zero received frames in that check. Both camera feeds stayed online after Studio restarted.

The operator confirmed power indicators at both the supply and the base. Studio subsequently saw J2–J7 return, followed by J1. Across 119 status checks over the next full minute, every check showed seven fresh angles, both cameras online and no error. Gravity assistance was off and recording was idle. The cause of the earlier silence on the new hub is still unknown.

If the adapter drops while idle, Studio discards the old connection and outstanding commands, then retries the connection every two seconds between attempts. Motor identification and a fresh seven-angle sample precede availability of the gravity control. A connection failure during powered assistance stops the control loop and attempts to disable all six axes. If torque-off is unconfirmed, keep the arm supported and verify its state at the rig.

Take 010 ended with a J4 feedback timeout after 4,166 paired samples. Studio reported gravity off and both cameras online. Restarting the idle collector restored passive encoder polling. All 60 checks over 30 seconds returned seven fresh angles and both cameras. The physical cause of the missed deadline is unknown.

## Next experiment

Use successful picks, empty grasps and slips to test whether a frontier VLM can identify the onset of a failure. Adapt the progress reward using evidence from both cameras. For example, award lift credit when the pin clears the table and travels with the jaws. Bookmark the last recoverable frame, reconstruct the arm, pin and target in Antioch, and see whether the original continuation reproduces the miss. Have an operator demonstrate a recovery from that state and retain both branches with the source episode and frame.

Hana has offered her Modal account for training and her Dreamscale Labs account for inference. Evaluate the baseline and corrected checkpoints on the same reserved physical layouts. Compare unaided successes and recurrences of the targeted failure out of attempts. [Team pitch](https://docs.google.com/document/d/1DZc-KAdvm5TBKZGI-VJZtmBjiW70AQKcFK6YXeqUA8M/edit?tab=t.0) · [Experiment plan](docs/alloy-hackathon/README.md)

## Code map

| File | Responsibility |
| --- | --- |
| [studio/launch.command](studio/launch.command) | Locates the local rig Python environment and PCBUSB library, builds the Swift camera helper, and starts the server. |
| [studio/hardware.py](studio/hardware.py) | Owns the CAN connection, raw encoder reads, RS gravity loop and torque-off cleanup. |
| [studio/camera.swift](studio/camera.swift) | Captures timestamped JPEG frames from an external camera by device ID. |
| [studio/app.py](studio/app.py) | Serves the localhost UI, controls the session and pairs fresh encoder and camera samples. |
| [studio/dataset.py](studio/dataset.py) | Assigns episode numbers, persists files and labels, and writes MCAP exports. |
| [studio/web](studio/web) | Capture and episode-review interface. |
