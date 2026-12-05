"""Train the B601-RS button policy on one Modal B200 using a pinned Hub dataset."""
import json
import os
from pathlib import Path
import subprocess
import contextlib
import io
import modal

app = modal.App("b601-button-pi05")
image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "git")
         .uv_pip_install("lerobot[training,pi]==0.6.1", "sentencepiece", "av", "torch==2.10.0", "torchvision==0.25.0")
         .env({"HF_HOME": "/runs/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"}))
volume = modal.Volume.from_name("b601-button-pi05-training", create_if_missing=True)
mounts = {"/runs": volume}
secrets = [modal.Secret.from_name("huggingface")]
dataset_id = "thehanazhang/b601-button-press-pi05"
base_id = "lerobot/pi05_base"
base_revision = "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
tokenizer_id = "google/paligemma-3b-pt-224"
model_id = "thehanazhang/b601-button-pi05-baseline"

def auth():
    if not os.getenv("HF_TOKEN"):
        for key in ("HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
            if os.getenv(key):
                os.environ["HF_TOKEN"] = os.environ[key]
                break

@app.function(image=image, volumes=mounts, secrets=secrets, timeout=1800, cpu=4)
def prepare(revision: str):
    from huggingface_hub import snapshot_download, HfApi
    from transformers import AutoTokenizer
    auth()
    print("Fetching dataset, pretrained weights and tokenizer on CPU", flush=True)
    snapshot_download(base_id, revision=base_revision, local_dir="/runs/pi05-base")
    AutoTokenizer.from_pretrained(tokenizer_id)
    volume.commit()
    import time
    for _ in range(120):
        info = HfApi().dataset_info(dataset_id, revision=revision)
        if any(f.rfilename == "meta/episode_splits.json" for f in info.siblings):
            break
        time.sleep(5)
    else:
        raise RuntimeError("The uploaded dataset manifest was unavailable")
    root = Path("/runs/data") / info.sha
    snapshot_download(dataset_id, repo_type="dataset", revision=info.sha, local_dir=root)
    # Use pose normalization from training clips only in the local working copy.
    stats = root / "meta/stats.json"
    values = json.loads(stats.read_text())
    values.update(json.loads((root / "meta/training_pose_stats.json").read_text()))
    stats.write_text(json.dumps(values))
    volume.commit()
    return info.sha

@app.function(image=image, gpu="B200", volumes=mounts, secrets=secrets, timeout=7200, cpu=12, memory=98304)
def train(revision: str, steps: int = 1000):
    import torch
    auth()
    assert "B200" in torch.cuda.get_device_name()
    root = Path("/runs/data") / revision
    split = json.loads((root / "meta/episode_splits.json").read_text())
    family = Path("/runs/checkpoints") / f"{revision[:12]}-{steps}"
    family.mkdir(parents=True, exist_ok=True)
    complete = sorted(family.glob("attempt-*/checkpoints/last/pretrained_model/config.json"))
    output = complete[-1].parents[3] if complete else family / f"attempt-{len(list(family.glob('attempt-*'))):03}"
    print(torch.cuda.get_device_name(), "train episodes", len(split["train"]), flush=True)
    args = ["lerobot-train", f"--dataset.repo_id={dataset_id}", f"--dataset.root={root}",
            f"--dataset.episodes={json.dumps(split['train'])}", "--dataset.video_backend=pyav",
            "--policy.type=pi05", "--policy.pretrained_path=/runs/pi05-base",
            "--policy.dtype=bfloat16", "--policy.device=cuda", "--policy.freeze_vision_encoder=true",
            "--policy.train_expert_only=true", "--policy.gradient_checkpointing=true",
            "--policy.empty_cameras=1", "--policy.n_action_steps=10",
            "--policy.push_to_hub=false", "--batch_size=8", "--num_workers=4",
            "--prefetch_factor=1", f"--steps={steps}", f"--save_freq={steps}",
            "--log_freq=25", "--wandb.enable=false", f"--output_dir={output}"]
    if not (output / "checkpoints/last/pretrained_model/config.json").is_file():
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              env={**os.environ, "PYTHONUNBUFFERED":"1"}) as process:
            loaded = False
            for line in process.stdout:
                print(line, end="", flush=True)
                if "All keys loaded successfully!" in line:
                    loaded = True
                if "Returning model without loading" in line or "Could not load state dict" in line:
                    process.terminate()
                    raise RuntimeError("Pretrained weight restoration failed")
            if process.wait() or not loaded:
                raise RuntimeError("Trainer failed or did not confirm complete pretrained weight restoration")
        volume.commit()
    checkpoint = (output / "checkpoints/last/pretrained_model").resolve()
    # Run the serialization round-trip with real examples from every held-out episode.
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.factory import make_pre_post_processors
    from torch.utils.data import default_collate
    ds = LeRobotDataset(dataset_id, root=root, video_backend="pyav")
    audit = io.StringIO()
    with contextlib.redirect_stdout(audit):
        policy = PI05Policy.from_pretrained(str(checkpoint)).eval().cuda()
    if "All keys loaded successfully!" not in audit.getvalue():
        raise RuntimeError("Saved checkpoint did not reload fully: " + audit.getvalue()[-1500:])
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(checkpoint),
                                         preprocessor_overrides={"device_processor":{"device":"cuda"}})
    errors = []
    hold_errors = []
    torch.manual_seed(1000)
    with torch.inference_mode():
        for ep in split["validation"]:
            m = ds.meta.episodes[ep]
            start, end = int(m["dataset_from_index"]), int(m["dataset_to_index"])
            for fraction in (.25, .5, .75):
                sample = ds[start + int((end-start-1)*fraction)]
                inp = pre(default_collate([sample]))
                pred = post(policy.predict_action_chunk(inp)[:,0,:]).detach().float().cpu().reshape(-1)
                assert pred.shape == (7,) and torch.isfinite(pred).all()
                errors.append((pred-sample["action"]).abs())
                hold_errors.append((sample["observation.state"]-sample["action"]).abs())
    metrics = {"frames":len(errors), "episodes":split["validation"],
               "one_step_mae_deg":torch.stack(errors).mean(0).tolist(),
               "hold_current_pose_mae_deg":torch.stack(hold_errors).mean(0).tolist()}
    (checkpoint / "validation.json").write_text(json.dumps(metrics, indent=2))
    (checkpoint / "b601_contract.json").write_text(json.dumps({
        "dataset":dataset_id, "dataset_revision":revision, "base":base_id, "base_revision":base_revision,
        "fps":15, "state_order":["J1","J2","J3","J4","J5","J6","gripper"],
        "actions":"absolute next measured joint angles in degrees",
        "images":list(policy.config.image_features), "steps":steps, "gpu":"B200", "episode_splits":split,
    }, indent=2))
    (checkpoint / "README.md").write_text(
        "---\nlibrary_name: lerobot\nbase_model: lerobot/pi05_base\ndatasets:\n- " + dataset_id +
        "\n---\n\n# B601-RS single-button policy\n\nA π0.5 action-expert fine-tune on 79 hand-guided button press attempts. "
        "The two camera feeds, six arm encoders and gripper are sampled at 15 Hz. "
        "Predictions are absolute next poses in degrees. The final checkpoint was reloaded for offline checks on take 009. "
        "See [offline errors](validation.json) for the per-axis comparison with holding the current pose and "
        "[deployment contract](b601_contract.json) for input order, units and revisions. Physical switch activation was unobserved.\n"
    )
    volume.commit()
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(model_id, private=True, exist_ok=True)
    assert api.model_info(model_id).private
    commit = api.upload_folder(repo_id=model_id, folder_path=checkpoint, commit_message="Add B601-RS pi0.5 baseline and held-out offline check")
    assert api.model_info(model_id,revision=commit.oid).sha == commit.oid
    return {"model":model_id, "revision":commit.oid, "validation":metrics}

@app.local_entrypoint()
def main(revision: str, steps: int = 1000):
    resolved = prepare.remote(revision)
    print(train.remote(resolved, steps), flush=True)

@app.function(image=image, cpu=1, timeout=90)
def check_environment():
    from importlib.metadata import version
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    print("pi05 imports OK", "lerobot", version("lerobot"), "torch", version("torch"))

@app.function(image=image, gpu="B200", volumes=mounts, secrets=secrets, timeout=1800, cpu=8, memory=98304)
def compare_losses(revision: str, steps: int = 1000):
    """Measure base and tuned flow loss on the same frames and noise draws."""
    auth()
    import gc
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.factory import make_pre_post_processors

    root = Path("/runs/data") / revision
    family = Path("/runs/checkpoints") / f"{revision[:12]}-{steps}"
    checkpoint = sorted(family.glob("attempt-*/checkpoints/last/pretrained_model/config.json"))[-1].parent.resolve()
    split = json.loads((root / "meta/episode_splits.json").read_text())
    config = PI05Config.from_pretrained(str(checkpoint))
    ds = LeRobotDataset(dataset_id, root=root, video_backend="pyav",
                        delta_timestamps={"action": [n / 15 for n in config.action_delta_indices]})
    pre, _ = make_pre_post_processors(config, pretrained_path=str(checkpoint),
                                      preprocessor_overrides={"device_processor":{"device":"cuda"}})
    indices = {"train_sample": [], "validation": []}
    for ep in split["train"] + split["validation"]:
        meta = ds.meta.episodes[ep]
        start, end = int(meta["dataset_from_index"]), int(meta["dataset_to_index"])
        if ep in split["validation"]:
            indices["validation"].extend(range(start, end))
        else:
            indices["train_sample"].extend(np.linspace(start, end-1, 4, dtype=int).tolist())
    result = {"dataset_revision":revision, "steps":steps, "episode_counts":{"train_sample":79,"validation":8},
              "frame_counts":{k:len(v) for k,v in indices.items()}, "loss":{}}
    for label, weights in [("base", "/runs/pi05-base"),("tuned",str(checkpoint))]:
        audit = io.StringIO()
        with contextlib.redirect_stdout(audit):
            policy = PI05Policy.from_pretrained(weights, config=config).eval().cuda()
        assert "All keys loaded successfully!" in audit.getvalue(), audit.getvalue()[-1200:]
        metrics = {}
        for group, subset in indices.items():
            all_losses = []
            for i, batch in enumerate(DataLoader(Subset(ds,subset), batch_size=4, shuffle=False, num_workers=2)):
                batch = pre(batch)
                # Paired draws for each base/tuned comparison, independent across batches.
                torch.manual_seed(95000+i)
                with torch.inference_mode():
                    losses, _ = policy(batch,reduction="none")
                all_losses.extend(losses.detach().float().cpu().tolist())
            assert np.isfinite(all_losses).all()
            metrics[group] = float(np.mean(all_losses))
            print(f"{label} {group}: {metrics[group]:.6f} ({len(all_losses)} frames)",flush=True)
        result["loss"][label] = metrics
        del policy
        gc.collect()
        torch.cuda.empty_cache()
    return json.dumps(result, indent=2)
