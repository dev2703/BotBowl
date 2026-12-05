"""Fine-tune the last four action-expert blocks and the action projection up to contact."""

import json
from pathlib import Path
import modal

app = modal.App("b601-button-contact-finetune")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "git")
    .uv_pip_install(
        "lerobot[training,pi]==0.6.1",
        "sentencepiece",
        "av",
        "torch==2.10.0",
        "torchvision==0.25.0",
    )
    .env(
        {
            "HF_HOME": "/runs/hf",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_file("training/contact/contact_inputs.py", "/root/contact_inputs.py")
    .add_local_file("training/contact/geometry.py", "/root/geometry.py")
    .add_local_file("assets/b601/b601.urdf", "/root/b601.urdf")
)
vol = modal.Volume.from_name("b601-button-pi05-training", create_if_missing=True)
secret = modal.Secret.from_name("huggingface")


@app.function(
    image=image,
    gpu="B200",
    volumes={"/runs": vol},
    secrets=[secret],
    cpu=8,
    memory=98304,
    timeout=3600,
)
def calibrate():
    import contextlib
    import hashlib
    import io
    import shutil
    import numpy as np
    import torch
    import pyarrow.parquet as pq
    from torch.utils.data import DataLoader, Subset
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.factory import make_pre_post_processors
    from geometry import tip
    from contact_inputs import (
        DATASET,
        DATA_REV as rev,
        PARENT,
        PARENT_REV as parent,
        fetch,
    )

    root = fetch(DATASET, rev, "dataset")
    ck = fetch(PARENT, parent)
    with (ck / "model.safetensors").open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "ae98d82a984db51b5da38b8962b2b68219511500dfdb0c4c8e9d1014da3ad9ca"
        )

    def load_policy(path):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            m = PI05Policy.from_pretrained(str(path)).eval().cuda()
        assert "All keys loaded successfully!" in buf.getvalue(), buf.getvalue()[-1200:]
        return m

    model = load_policy(ck)
    pre, post = make_pre_post_processors(
        model.config,
        pretrained_path=str(ck),
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )
    ds = LeRobotDataset(DATASET, root=root, video_backend="pyav")
    split = json.loads((root / "meta/episode_splits.json").read_text())
    records = json.loads((root / "meta/segmentation.json").read_text())["episodes"]
    meta = {e["episode_index"]: e for e in records}
    rows = []
    for file in sorted(root.glob("data/*/*.parquet")):
        rows += pq.read_table(
            file,
            columns=[
                "index",
                "episode_index",
                "source.frame",
                "observation.state",
                "action",
            ],
        ).to_pylist()
    rows.sort(key=lambda r: r["index"])
    assert all(r["index"] == i for i, r in enumerate(rows))
    states = np.array([r["observation.state"] for r in rows])
    actions = np.array([r["action"] for r in rows])
    ids = np.array([r["episode_index"] for r in rows])
    src = np.array([r["source.frame"] for r in rows])
    ends = {int(e): np.flatnonzero(ids == e)[-1] for e in np.unique(ids)}
    contacts = {
        e: int(np.flatnonzero((ids == e) & (src == m["visual_evidence_frame"]))[0])
        for e, m in meta.items()
    }
    # Source take 007 selects the edit strength. Take 009 is opened for final scoring only.
    dev = [e for e in split["train"] if meta[e]["source_episode"] == 7]
    fit = sorted(set(split["train"]) - set(dev))
    held = split["validation"]
    assert not (set(fit) & set(dev) or set(split["train"]) & set(held))
    centers = {
        s: np.median(
            tip(states[[contacts[e] for e in fit if meta[e]["target"] == s]]), axis=0
        )
        for s in ("left", "right")
    }

    def predict(indices, seed):
        outputs = []
        loader = DataLoader(
            Subset(ds, indices), batch_size=8, num_workers=3, prefetch_factor=1
        )
        with torch.inference_mode():
            for n, batch in enumerate(loader):
                torch.manual_seed(seed + n)
                chunk = model.predict_action_chunk(pre(batch))
                outputs.append(chunk[:, :10].float().cpu().numpy())
        return np.concatenate(outputs)

    with torch.no_grad():
        offset = post(torch.zeros(1, 7, device="cuda")).float().cpu().numpy().reshape(7)
        scale = (
            post(torch.ones(1, 7, device="cuda")).float().cpu().numpy().reshape(7)
            - offset
        )

    def probe(eps, seed, full=False):
        if full:
            idx = np.flatnonzero(np.isin(ids, eps)).tolist()
        else:
            idx = sorted({contacts[e] - h for e in eps for h in [5, 7, 9, 10]})
        pred = predict(idx, seed) * scale + offset
        tracker = {i: n for n, i in enumerate(idx)}
        probes = []
        for e in eps:
            c = contacts[e]
            for h in [5, 7, 9, 10]:
                n = tracker[c - h]
                p = tip(pred[n, h - 1])
                t = tip(states[c])
                # Use actual demonstrated tip as target; translate opposite-side
                # reference by the inter-button displacement learned from fit takes.
                s = meta[e]["target"]
                other = "left" if s == "right" else "right"
                opp = t + centers[other] - centers[s]
                errs = [p - t, p - opp]
                xy = np.linalg.norm(np.array(errs)[:, :2], axis=1)
                probes.append(
                    dict(
                        episode=e,
                        side=s,
                        h=h,
                        xy=float(xy[0]),
                        z=float(errs[0][2]),
                        any_hit=bool(
                            any(
                                v <= 12 and abs(err[2]) <= 8 for v, err in zip(xy, errs)
                            )
                        ),
                        requested_hit=bool(xy[0] <= 12 and abs(errs[0][2]) <= 8),
                        requested_nearest=bool(xy[0] < xy[1]),
                        tip_mm=p.tolist(),
                        target_mm=t.tolist(),
                    )
                )
        report = {
            "xy": float(np.mean([r["xy"] for r in probes])),
            "abs_z": float(np.mean([abs(r["z"]) for r in probes])),
            "any_hits": sum(r["any_hit"] for r in probes),
            "probes": probes,
        }
        if full:
            errors = {}
            for h in [1, 5, 10]:
                valid = [n for n, i in enumerate(idx) if i + h - 1 <= ends[ids[i]]]
                errors[h] = float(
                    np.abs(
                        pred[valid, h - 1, :6]
                        - actions[np.array(idx)[valid] + h - 1, :6]
                    ).mean()
                )
            report["arm_mae"] = errors
        return report

    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
    import torch.nn.functional as F
    import gc

    # Use only approach observations and the marked press pose. Each trajectory
    # ends at that observed pose, avoiding withdrawal as a second target.
    train_ids = []
    for ep in fit:
        first = int(np.flatnonzero(ids == ep)[0])
        c = contacts[ep]
        train_ids += np.unique(
            np.linspace(first, c, min(24, c - first + 1), dtype=int)
        ).tolist()
    ix = np.asarray(train_ids)
    contact = np.array([contacts[ids[i]] for i in ix])
    h = np.arange(1, model.config.chunk_size + 1)
    # Advance along the demonstrated path by up to four frames to counter the
    # observed lag. Saturation at the annotated pose bounds commanded depth.
    goal = np.minimum(ix[:, None] + h + 4, contact[:, None])
    goal = (states[goal] - offset) / scale
    targets = F.pad(
        torch.as_tensor(goal, device="cuda", dtype=torch.float32),
        (0, model.config.max_action_dim - 7),
    )
    vision = [[], [], []]
    tokens = []
    masks = []
    with torch.no_grad():
        for b in DataLoader(
            Subset(ds, train_ids), batch_size=8, num_workers=3, prefetch_factor=1
        ):
            b = pre(b)
            views, _ = model._preprocess_images(b)
            for i, v in enumerate(views):
                vision[i].append(v.detach().half())
            tokens.append(b[OBS_LANGUAGE_TOKENS].detach())
            masks.append(b[OBS_LANGUAGE_ATTENTION_MASK].detach())
    vision = [torch.cat(x) for x in vision]
    tokens = torch.cat(tokens)
    masks = torch.cat(masks)
    model.requires_grad_(False)
    layers = model.model.paligemma_with_expert.gemma_expert.model.layers
    for block in layers[-4:]:
        block.requires_grad_(True)
    model.model.action_out_proj.requires_grad_(True)
    # Optimize in float32, also when a trainable parent parameter stores BF16.
    trainable = [p for p in model.parameters() if p.requires_grad]
    # The reference implementation expects its matrix dtypes to match. AdamW
    # updates float master copies and casts updated parameters back for inference.
    masters = [torch.nn.Parameter(p.detach().float().clone()) for p in trainable]
    opt = torch.optim.AdamW(masters, lr=4e-5, weight_decay=0.005, fused=True)
    initial = probe(dev, 5000)
    print(
        "dev parent", initial["any_hits"], initial["xy"], initial["abs_z"], flush=True
    )
    scores = {"0": {k: v for k, v in initial.items() if k != "probes"}}
    rng = np.random.default_rng(991)
    per_ep = {e: np.flatnonzero(ids[ix] == e) for e in fit}
    pools = {
        side: [e for e in fit if meta[e]["target"] == side]
        for side in ("left", "right")
    }
    best = (-1, float("-inf"))
    winner = 0
    best_state = None
    torch.manual_seed(7789)
    for step in range(1, 361):
        take = [
            int(rng.choice(per_ep[rng.choice(pools[side])]))
            for side in ["left", "right"] * 4
        ]
        batch_idx = torch.tensor(take, device="cuda")
        ims = [v[batch_idx].float() for v in vision]
        imasks = [
            torch.full((8,), j < 2, device="cuda", dtype=torch.bool) for j in range(3)
        ]
        tgt = targets[batch_idx]
        noise = model.model.sample_noise(tgt.shape, tgt.device)
        t = model.model.sample_time(len(take), tgt.device)
        losses = model.model.forward(
            ims, imasks, tokens[batch_idx], masks[batch_idx], tgt, noise, t
        )
        loss = 0.8 * losses[:, :10, :6].mean() + 0.2 * losses[:, :, :7].mean()
        loss.backward()
        for m, p in zip(masters, trainable, strict=True):
            m.grad = p.grad.detach().float()
            p.grad = None
        torch.nn.utils.clip_grad_norm_(masters, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for m, p in zip(masters, trainable, strict=True):
                p.copy_(m)
        if step % 60 == 0:
            print("train", step, float(loss.detach()), flush=True)
        if step in [120, 240, 360]:
            p = probe(dev, 5000)
            scores[str(step)] = {k: v for k, v in p.items() if k != "probes"}
            print("dev", step, p["any_hits"], p["xy"], p["abs_z"], flush=True)
            rank = (p["any_hits"], -p["xy"] - p["abs_z"])
            if rank > best:
                winner = step
                best = rank
                best_state = [p.detach().cpu().clone() for p in trainable]
    assert best_state is not None
    with torch.no_grad():
        for p, v in zip(trainable, best_state, strict=True):
            p.copy_(v)
    del opt, masters, vision, best_state
    gc.collect()
    from uuid import uuid4

    output = Path("/runs/contact-runs") / uuid4().hex
    output.mkdir(parents=True)
    model.save_pretrained(output)
    for f in ck.iterdir():
        if f.is_file() and (
            f.name == "config.json"
            or f.name.startswith("policy_preprocessor")
            or f.name.startswith("policy_postprocessor")
        ):
            shutil.copy2(f, output / f.name)
    results = {
        "parent": parent,
        "dataset_revision": rev,
        "fit_episodes": fit,
        "development_episodes": dev,
        "validation_episodes": held,
        "steps": winner,
        "development": scores,
        "validation": {},
        "training_observations": len(train_ids),
        "path": str(output),
    }
    (output / "fit_report.json").write_text(json.dumps(results))
    vol.commit()
    print("PERSISTED", str(output), flush=True)
    model = load_policy(output)
    rounds = [probe(held, seed, True) for seed in (9000, 19000, 29000)]
    results["validation"]["candidate"] = rounds
    model = load_policy(ck)
    results["validation"]["parent"] = [
        probe(held, seed, True) for seed in (9000, 19000, 29000)
    ]
    (output / "score_report.json").write_text(json.dumps(results))
    vol.commit()
    return results


@app.local_entrypoint()
def main():
    results = calibrate.remote()
    local = Path("outputs") / Path(results["path"]).name
    local.mkdir(parents=True, exist_ok=True)
    (local / "contact_train_results.json").write_text(json.dumps(results, indent=2))
    print("Checkpoint on Modal:", results["path"])
    print("Selected training step", results["steps"], flush=True)
