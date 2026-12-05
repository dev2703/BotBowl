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
