# BotBowl

Training a **Seeed Studio reBot Arm B601** (6+1 DoF open-source robot arm) to **set up bowling pins** and **knock them down** using **Antioch** cloud simulation (NVIDIA Isaac Lab) and **Alloy Robotics** for mission data storage, replay, and diagnostics.

The custom B601-RS is available as a fixed-base PhysX USD and a portable URDF. It includes the loop jaws, compact wrist webcam and recessed side camera. [Robot assets and Antioch preview commands](assets/b601/README.md)

For the Alloy hackathon, start with the [B601-RS pin pick-and-place proposal](docs/alloy-hackathon/README.md). It describes how to use side-camera video and hardware telemetry to find correction points, label task progress, and evaluate a policy update.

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
- An **Alloy Robotics** account and API key (for mission logging & replay)

### 1. Clone and Install Dependencies

```bash
git clone https://github.com/dev2703/BotBowl.git
cd BotBowl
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

Edit `.env` with your Alloy Robotics credentials:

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

You can connect coding assistants (Claude Code, Cursor, Codex, etc.) to Alloy via MCP to query mission storage via SQL, inspect failed pin-setup/knockdown episodes, and summarize policy regressions directly from your editor.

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
