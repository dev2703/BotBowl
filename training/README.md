# B601-RS button pressing

The public LeRobot v3 dataset contains 88 episodes and 4,502 frames from takes 005–010. Each task names the red button on the left or right in the stored side view. Switch activation was not instrumented. The baseline uses 79 training episodes. Take 009 supplies eight held-out episodes, and one visible miss in take 010 is reserved for review. The ambiguous sweep immediately before the interruption is excluded. [Hugging Face dataset](https://huggingface.co/datasets/thehanazhang/b601-button-press-pi05/tree/7d36436053fc48d496fdac2ca55f3c7d2cf1b771)

## Get the data

With Git LFS installed, run these commands in the BotBowl checkout.

```sh
git lfs install
git submodule update --init datasets/button-press
git -C datasets/button-press lfs pull
```

The [segmentation manifest](https://huggingface.co/datasets/thehanazhang/b601-button-press-pi05/blob/7d36436053fc48d496fdac2ca55f3c7d2cf1b771/meta/segmentation.json) maps each exported episode to its source frames. The [split manifest](https://huggingface.co/datasets/thehanazhang/b601-button-press-pi05/blob/7d36436053fc48d496fdac2ca55f3c7d2cf1b771/meta/episode_splits.json) identifies training, validation and review episodes. Hugging Face and the Modal launcher can download the dataset independently of the submodule checkout.

## Train on one Modal B200

The [launcher](modal_pi05.py) uses LeRobot 0.6.1, frozen vision and language weights, a trainable action expert, bfloat16 and a batch size of eight. The first baseline uses 1,000 optimizer steps. It saves the optimizer state and final checkpoint on a Modal volume and publishes the validated model to a private Hugging Face model repo. For a different account, set `model_id` in the launcher to a repo you own and configure the Modal secret named `huggingface` with an HF_TOKEN that can read the PaliGemma tokenizer and write that model. The dataset can be downloaded anonymously.

```sh
modal run --detach training/modal_pi05.py --revision 7d36436053fc48d496fdac2ca55f3c7d2cf1b771 --steps 1000
```

After the checkpoint is on the same Modal volume, compare base and tuned flow-matching loss on identical noise draws. The evaluation uses every frame of held-out take 009 and four evenly spaced frames per training episode.

```sh
modal run training/modal_pi05.py::compare_losses --revision 7d36436053fc48d496fdac2ca55f3c7d2cf1b771 --steps 1000
```

## Inference contract

Supply the two recorded RGB views and seven angles in J1–J6, gripper order. Samples use a nominal 15 Hz clock. Both state and action are absolute joint angles in degrees, including the gripper. The training action is the next measured pose, with a hold on each terminal frame. The checkpoint includes the training-only normalization, the preprocessor and postprocessor, and a contract recording the image-feature order. The policy uses a masked third camera slot. The offline check compares first-action error with a hold-current-pose baseline. Physical button success requires a task-level evaluation.

Dreamscale accepts LeRobot π0.5 checkpoints with a custom embodiment. Inspect the checkpoint using `dreamscale deployments inspect hf://thehanazhang/b601-button-pi05-baseline --base pi0.5` from an account with access to the private model. Use the saved camera order, 15 Hz and seven-axis widths when configuring the custom B601-RS. [Dreamscale deployments](https://pypi.org/project/dreamscale/#deployments-your-own-fine-tunes)

## Contact checkpoint

The contact launchers select the standalone `thehanazhang/b601-button-pi05-contact-v1` weights. They support a cloud connection check, a prediction on a verified public sample, a six-chunk attempt and continuous execution. [Contact training and evaluation](contact/README.md) · [Launcher commands](../README.md#b601-button-contact-inference)

## Dreamscale inference

The button wrapper defaults to the deployment `clove-robotics/b601-button-pi05-step-3000-2`, sourced from [the step-3000 checkpoint](https://huggingface.co/thehanazhang/b601-button-pi05-step-3000/tree/c64fb03703a0a84153c64ce496d6e4d9a8512949). The powered launcher verifies the HF revision before acquiring the hardware. If several deployments serve this revision, pass the desired slug with `--deployment`. Authenticate with `dreamscale login`. With Python 3.12 and `uv`, run this from the repo root to send one saved Studio observation and print the predicted joint targets as JSON.

```sh
uv run inference/dreamscale_buttons.py \
  --take data/botbowl/episode-000009 --frame 40 --button right
```

For repeated predictions, keep the session open. Pass matched wrist and side RGB images as uint8 arrays in height × width × 3 order. The seven state values are measured angles in degrees. Each returned row contains the six predicted arm angles and the fixed J7 setpoint, spaced at 15 Hz. When calling `connect()` directly, J7 is latched from the first observation or from an explicit `gripper_hold_deg`. Actual measured J7 remains part of every observation. Left and right refer to the button positions in the stored side view. The wrapper only returns predictions.

```python
from inference.dreamscale_buttons import connect

with connect() as policy:
    chunk_deg = policy.predict(
        wrist_rgb=wrist_frame, side_rgb=side_frame,
        state_deg=encoder_angles, button="right",
    )
```

### Powered approach on the button rig

From the BotBowl repo on the rig Mac, stop Studio and start with the arm resting at its calibrated base, jaws empty, and the swept path clear. Run the launcher in an interactive terminal with the physical stop in reach.

```sh
uv run inference/start_buttons.py --button right --execute
```

To try the original Australian 1,000-step deployment with J7 pinned, add `--deployment baseline`. Omitting this option selects step 3,000.

The launcher acquires the Studio and Clove hardware locks and starts both cameras. It uses the local RS driver and checks the motor map, gains and dynamics model against the recording rig. Both buttons share a start pose based on the training mean in `inference/button_training_start.json`. The launcher adds 3° of shoulder pitch (J2) to lean forward and down, and takes the J7 target from the startup encoder reading. The button argument chooses the instruction for inference.

In execution mode Dreamscale connects while torque is off. After preflight and motor enable, the approach has five seconds to move and verify arrival. The six arm references accelerate and decelerate together, with a peak of 22°/s. The gripper holds the encoder angle measured at startup with the native force-limited controller. The same setpoint replaces J7 on every action returned by the live wrapper. Arrival requires a full second with all six arm joints within 5° of their final targets and up to 1° of movement per arm joint. The 3° tracking limit applies while the reference is moving. With `--execute`, the launcher takes a fresh pair of wrist and side images with a matched encoder reading, requests ten 15 Hz action rows, and drives J1–J6. It repeats from the measured pose for up to six chunks (60 policy steps). The arm holds between predictions. After the last chunk it holds the final pose until supported release. The operator verifies whether the button actuated.

Each predicted arm angle is clamped to its calibrated joint limits and the range reachable from the previous command at 22°/s. During motion the launcher also clamps the command to the measured tracking window. A missing or nonfinite axis holds its previous bounded target for that row. Each chunk reports how many values were clamped or held. A stale observation triggers a fresh request. Two stale replies, an invalid chunk shape, a lost worker or a sensor fault stop the rollout. Terminal displays round to whole degrees. Motor control and policy observations retain encoder precision.

Use `--continuous` in place of `--execute` to keep requesting and executing fresh chunks until an operator stop or fault. Both modes rely on the operator to recognize a successful press. Press Ctrl-C to stop targets, then support the arm and type `release`.

Omit both execution flags to approach the start and preview one prediction as JSON. Use `--check` for read-only preflight or `--position-only` to approach and hold without Dreamscale. A timeout, stale feedback, motor protection event, excessive tracking error or Ctrl-C stops further targets. After an interruption during motion, the launcher requests a stationary hold only when motor health and measured angles are fresh. Support the arm before typing `release` and pressing Enter to switch torque off. A CAN fault can cause loss of support. If torque-off acknowledgement fails, the Mac driver retains its armed latch. Keep the arm supported and use the physical cutoff.

The rig defaults to `~/b601 RS` for the teaching configuration and `~/clove-robotics` for the installed native Mac driver and its Python environment. Override these paths with `BOTBOWL_RIG` and `BOTBOWL_CLOVE` if needed. The camera helper builds automatically with Swift. Cloud predictions use the signed-in Dreamscale account in the launcher's uv environment.
