# B601 button contact checkpoint

The original policy sometimes reached press height between the two caps. In one recorded left-button run the tip was 31 mm from the left press position at approximately the demonstrated height. In 74 of the 79 training attempts the final pose was at least 25 mm above the marked press. The contact fine-tune treats that marked pose as the endpoint.

![Two recorded arm trajectories superimposed on the demonstrated button locations](button-flight-paths.png)

## Model and serving contract

| Setting | Value |
| --- | --- |
| Hugging Face model | `thehanazhang/b601-button-pi05-contact-v1` |
| Revision on `main` | `ac422e07b0b7c3d625686468b228de441eefa906` |
| SHA-256 of `model.safetensors` | `331ad1fe1d3d342710b9ae24e781b72134c71ce031f0b669ae92eaa3396eeb8c` |
| Dreamscale | `pi0.5`, deployment `clove-robotics/b601-button-pi05-contact-v1`, Australia |
| Ordered cameras | `observation.images.wrist`, then `observation.images.side`, RGB |
| State and action | Absolute encoder degrees in J1–J6, gripper order |
| Action timing | 50 predicted steps, 10 returned per chunk, 15 Hz |
| Instructions | `Press the left red button.` or `Press the right red button.` (side-camera view) |

The local launcher pins the model revision and holds the gripper at its startup angle. To repeat the cloud-only prediction on the published take 009, frame 40, fetch the pinned [dataset submodule](../README.md#get-the-data), then run this from the repo root:

```sh
./inference/connect-b601.command --dataset "$PWD/datasets/button-press"
```

The script checks the Parquet shard against its published SHA-256 before sending the two RGB views and the encoder vector. The Dreamscale call on its own is:

```python
import dreamscale

with dreamscale.connect("pi0.5", deployment="clove-robotics/b601-button-pi05-contact-v1") as policy:
    print(policy.contract.camera_keys, policy.contract.action_hz)
```

## Fine-tuning

Starting from step 3000, the fit used 1,460 observations from 65 episodes. Labels follow each demonstration four frames ahead and hold at its marked press. Only the last four action-expert transformer blocks and the output projection were trained. Fourteen take 007 episodes selected the 360-step checkpoint. The eight take 009 episodes were excluded from fitting and step selection. They had previously been used to reject an output-projection-only edit that reduced horizontal error but scored 3/96 marked contacts against the parent’s 4/96.

Use an authenticated Modal environment with a `huggingface` secret containing `HF_TOKEN` with read access to the PaliGemma tokenizer. Run these separately from the repo root. Each command requests a B200. Training creates a new checkpoint directory on the `b601-button-pi05-training` volume and prints its path. Replay defaults to the published contact weights. To evaluate a new run, pass its printed path with `--path`.

```sh
modal run training/contact/train.py
modal run training/contact/replay.py
```

The scripts fetch the pinned parent, dataset and checkpoint as needed. Local JSON results are written under `outputs/`. [Parent revision](https://huggingface.co/thehanazhang/b601-button-pi05-step-3000/tree/c64fb03703a0a84153c64ce496d6e4d9a8512949) · [Dataset revision](https://huggingface.co/datasets/thehanazhang/b601-button-press-pi05/tree/7d36436053fc48d496fdac2ca55f3c7d2cf1b771) · [Published checkpoint](https://huggingface.co/thehanazhang/b601-button-pi05-contact-v1/tree/ac422e07b0b7c3d625686468b228de441eefa906)

## Validation

A geometric contact match means the estimated tool tip is within 12 mm horizontally and 8 mm vertically of a demonstrated contact position. The denominators below include repeated noise seeds on the same held-out fixture. Physical contact, applied force and switch latching were unmeasured.

| Take 009 measure | Step 3000 | Contact v1 |
| --- | ---: | ---: |
| Either-button match at the marked press | 4/96 | 17/96 |
| Either-button match during a speed-limited approach | 3/64 | 20/64 |
| Left the midpoint band after 10 bounded actions | 10/32 | 26/32 |
| Reached either contact region within six replayed chunks | 2/32 | 8/32 |
| Left recorded camera-pose coverage before contact in six chunks | 27/32 | 24/32 |
| Mean absolute horizontal error at the marked press | 18.7 mm | 17.9 mm |
| Mean absolute height error at the marked press | 47.6 mm | 18.5 mm |
| Mean signed height error (positive above the marked pose) | +40.6 mm | −13.6 mm |
| Raw endpoints more than 8 mm below the marked pose | 14/96 | 57/96 |

The worst raw contact-model endpoint was 61.1 mm below the marked pose. The six-chunk replay assumes ideal tracking and substitutes recorded cameras from nearby poses. It stops when the translation mismatch exceeds 25 mm or any joint mismatch exceeds 12°. A physical hit rate cannot be inferred from these replays. [Summary by episode](summary.json) · [Paired predictions and training split](https://huggingface.co/thehanazhang/b601-button-pi05-contact-v1/blob/ac422e07b0b7c3d625686468b228de441eefa906/validation.json) · [Per-trial replay results](https://huggingface.co/thehanazhang/b601-button-pi05-contact-v1/blob/ac422e07b0b7c3d625686468b228de441eefa906/limited_replay.json)
