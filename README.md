# E-Slopper

Training a **Seeed Studio reBot Arm B601** (6+1 DoF open-source robot arm) to **set up bowling pins** and **knock them down** using **Antioch** cloud simulation (NVIDIA Isaac Lab) and **Alloy Robotics** for mission data storage, replay, and diagnostics.

The custom B601-RS is available as a fixed-base PhysX USD and a portable URDF. It includes the loop jaws, compact wrist webcam and recessed side camera. [Robot assets and Antioch preview commands](assets/b601/README.md)

For the Alloy hackathon, start with the [B601-RS pin pick-and-place proposal](docs/alloy-hackathon/README.md). It describes how to use side-camera video and hardware telemetry to find correction points, label task progress, and evaluate a policy update.

## B601 button contact inference

The contact policy uses the wrist and side cameras and seven measured joint angles to approach a red button. Dreamscale serves `clove-robotics/b601-button-pi05-contact-v1` at 15 Hz. A prediction on public take 009, frame 40 returned ten finite seven-axis targets. [Pinned Hugging Face checkpoint](https://huggingface.co/thehanazhang/b601-button-pi05-contact-v1/tree/ac422e07b0b7c3d625686468b228de441eefa906)

From the repo root, with `uv` installed and a signed-in Dreamscale account, check the cloud connection:

```sh
./inference/connect-b601.command
```

On the calibrated B601-RS rig, stop Studio, start at the supported base with empty jaws and keep the physical stop in reach. Run **one** command in an interactive terminal:

```sh
# Run one supervised attempt (up to six action chunks)
./inference/run-b601-contact.command

# Run continuously, including after contact, until the operator stops it
./inference/run-b601-continuous.command
```

Choose `left` or `right` as seen in the side camera. Press **Ctrl-C** to stop new targets, support the arm, then type `release` and press Enter to disable torque. [Rig setup, joint limits and release behavior](training/README.md#powered-approach-on-the-button-rig)

In speed-limited offline replay, the contact model reached either button’s scoring region in **20/64** approaches, up from **3/64** for the parent. From midway between the buttons it left the gap in **26/32** replays, up from **10/32**. Physical contact with this checkpoint remains unverified. Raw targets averaged **13.6 mm below** the demonstrated press height. [Training, scoring method and flight paths](training/contact/README.md)

## Button pressing baseline

The B601-RS button dataset contains 88 single-attempt episodes with both cameras and seven encoder angles. Take 010 supplies 32 training attempts and one miss reserved for review. Take 009 is the eight-episode holdout. The dataset is pinned at `datasets/button-press`. [Public dataset](https://huggingface.co/datasets/thehanazhang/b601-button-press-pi05/tree/7d36436053fc48d496fdac2ca55f3c7d2cf1b771) · [Train π0.5 on Modal B200](training/README.md)

## Local capture and labelling UI

Start with the [local rig handover](HANDOVER.md) for the last verified hardware state, the first supervised take, and recovery from encoder timeouts.

On the rig Mac, run `studio/launch.command` and open [BotBowl Studio](http://127.0.0.1:8765). It uses the existing B601-RS teaching installation at `~/b601 RS`, its MotorBridge/Pinocchio Python environment, and the two external USB cameras. To use another installation, set `BOTBOWL_RIG` and, if needed, `BOTBOWL_PYTHON`. The launcher compiles the camera helper with Swift and installs the MCAP writer locally using `uv` on first launch.

1. In **Capture**, check both views and enter the dataset label. Camera roles are assigned by USB device ID. Override `BOTBOWL_WRIST_ID` and `BOTBOWL_SIDE_ID` before launch if the mounts or ports change.
2. Support the arm and switch on **Gravity compensation**. The six arm axes use the rig’s teaching gravity model. The gripper is hand-guided passively and its encoder is recorded. Click **Record episode**, demonstrate the task, then click **Finish episode**. Assistance stays on between takes. Support the arm before switching it off. Closing the server or losing the operator heartbeat for ten seconds releases assistance.
3. In **Episode library**, scrub through both camera frames and the seven joint readings. Set the outcome, failure mode, notes, and phase markers. Each phase starts at its marked frame. Click **Save labels** and use **Export MCAP** to download the labelled episode for Alloy.

Episodes are numbered automatically and stored under `data/botbowl/episode-000001/` and subsequent directories. Each contains `encoders.csv`, timestamped camera references to JPEGs in `wrist/` and `side/`, and `episode.json` with the labels. The recorder targets 20 paired samples per second. The CSV preserves actual timestamps for the encoder sweep and each camera frame. All seven measured angles are saved in degrees to one decimal place. The gravity controller uses the original unrounded readings.

---

## Project Focus

BotBowl targets a full closed-loop robotic bowling cycle with a desktop 6+1 DoF manipulator:

1. **Pin Setup (Precision Pick & Place):** Locate, grasp, and place bowling pins upright into a target bowling formation.
2. **Pin Knockdown (Dynamic Manipulation):** Grasp and roll/launch a bowling ball (or execute a strike trajectory) to knock down the standing pins.
3. **Autonomous Reset & Evaluation:** Detect remaining standing pins, clear fallen pins, reset the formation, and log every episode for sim-to-real validation.

---

## Hardware Target: reBot Arm B601

The [Seeed Studio reBot Arm B601](https://www.seeedstudio.com/) is an open-source (CERN-OHL-W 2.0) 6+1 DoF desktop robotic arm designed for embodied AI, imitation learning, and reinforcement learning:

| Spec | B601-DM | B601-RS |
| :--- | :--- | :--- |
| **Degrees of Freedom** | 6 joints + 1 gripper (6+1 DoF) | 6 joints + 1 gripper (6+1 DoF) |
| **Motors** | Damiao (DM) via serial bridge | RobStride (RS) via native CAN |
| **Reach** | ~754 mm | ~754 mm |
| **Rated Payload** | ~1.5 kg | ~2.5 kg (max 5 kg) |
| **Repeatability** | ±0.2 mm | ±0.1 mm |
| **Ecosystem** | Isaac Sim / Isaac Lab, LeRobot, ROS 2 | Isaac Sim / Isaac Lab, LeRobot, ROS 2 |

---

## Stack Overview

- **[Antioch](https://antioch.com/) (`antioch-sim[isaac-lab]`)**: Cloud-hosted robotics simulation and validation platform running NVIDIA Isaac Lab. Used for parallelized training, domain randomization, and headless evaluation of B601 pin-setting and knockdown policies without requiring a local GPU rig.
- **[Alloy Robotics](https://www.usealloy.ai/) (`alloy-sdk`)**: Robotics mission storage, 3D replay, and AI-assisted diagnostics. Used to ingest simulation and real-robot recordings (`.mcap`, ROS bags, telemetry), inspect joint/contact failures, and query episode metrics across runs.

---

## Getting Started

### Prerequisites

- **Python 3.12** (required by both `antioch-sim` and `alloy-sdk`)
- **[uv](https://docs.astral.sh/uv/)** package manager
- An **Antioch** account (for cloud simulation sessions)
- Access to the **Alloy Agent Platform** for mission upload, replay, and agent chat. Programmatic Storage uploads also require an SDK API key.

### 1. Clone and Install Dependencies

```bash
git clone https://github.com/dev2703/E-Slopper.git
cd E-Slopper
uv sync
```

Activate the virtual environment:

```bash
# macOS / Linux
source .venv/bin/activate
```

*(Alternatively, prefix commands with `uv run ...` without activating.)*

### 2. Configure Environment Variables

Copy the example environment file and add your credentials:

```bash
cp .env.example .env
```

For Storage SDK uploads, edit `.env` with your Alloy Robotics credentials:

```bash
export ALLOY_API_KEY="ak_..."
export ALLOY_DATA_URL="https://data.usealloy.ai"
```

---

## Antioch Setup (Cloud Simulation & Training)

Antioch runs NVIDIA Isaac Lab simulations on cloud GPUs directly from the CLI.

### Authenticate & Initialize

```bash
# Sign in to your Antioch account
uv run antioch auth login

# Set up the project and scaffold a first workflow (or initialize antioch.yaml)
uv run antioch setup
# Alternatively: uv run antioch init
```

### Start a Session & Run Simulations

```bash
# Start a cloud simulation session
uv run antioch session start

# Run workflows, scenarios, or open a cloud JupyterLab kernel
uv run antioch workflow --help
uv run antioch scenario --help
uv run antioch jupyter --help
```

---

## Alloy Robotics Setup (Telemetry, Replay & Analysis)

Alloy Robotics stores and visualizes both simulated rollouts and real-world B601 runs.

### Ingesting Data

- **Python SDK (`alloy-sdk`)**: Stream episode recordings, metrics, and `.mcap` logs directly from training/evaluation scripts or CI pipelines using `ALLOY_API_KEY` and `ALLOY_DATA_URL`.
- **Alloy Edge**: Install the Alloy Edge daemon on the B601 host/base station and point it at your local recording directory to automatically sync real-robot runs (`.mcap` / ROS bags) to Alloy Mesh Storage.
- **Web Upload**: Drag and drop `.mcap` or `.bag` files directly into the [usealloy.ai](https://www.usealloy.ai) dashboard for instant 3D replay and topic inspection.

### Agentic / MCP Integration (Optional)

For browser sign-in, a first mission, and the optional Codex MCP connection, follow the [BotBowl Alloy agent setup](docs/alloy-hackathon/README.md#set-up-the-alloy-agent).

---

## Repository Structure

```text
BotBowl/
├── .env.example        # Environment variable template (Alloy / Antioch keys)
├── .python-version     # Pinned to Python 3.12 for antioch-sim & alloy-sdk
├── pyproject.toml      # Project metadata and uv dependencies
├── uv.lock             # Locked dependency versions
├── main.py             # Entrypoint script
└── README.md           # Project overview and setup guide
```

---

## Roadmap

- [ ] Initialize Antioch workspace (`antioch init`) and load the B601 URDF/USD asset into Isaac Lab
- [ ] Build the bowling lane scene (pins, ball, table workspace, camera sensors)
- [ ] Implement pin-setup environment and reward/teleoperation pipeline
- [ ] Implement ball-rolling / pin-knockdown policy
- [ ] Stream simulation rollouts and real B601 telemetry to Alloy Robotics for 3D replay & evaluation
- [ ] Sim-to-real transfer onto physical reBot Arm B601 hardware
