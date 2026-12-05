"""Replay the parent and contact policy on take 009 under the rig speed limit."""

import json
from pathlib import Path
import modal

app = modal.App("b601-button-replay")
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
    memory=98304,
    cpu=8,
    timeout=1200,
)
def check(path):
    import numpy as np
    import torch
    import pyarrow.parquet as pq
    from torch.utils.data import default_collate
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.factory import make_pre_post_processors
    from geometry import tip
    from contact_inputs import (
        DATASET,
        DATA_REV as rev,
        PARENT,
        PARENT_REV,
        CONTACT,
        CONTACT_REV,
        fetch,
    )

    root = fetch(DATASET, rev, "dataset")
    ck = fetch(PARENT, PARENT_REV)
    candidate = Path(path) if path else fetch(CONTACT, CONTACT_REV)
    ds = LeRobotDataset(DATASET, root=root, video_backend="pyav")
    labels = json.loads((root / "meta/segmentation.json").read_text())["episodes"]
    eps = json.loads((root / "meta/episode_splits.json").read_text())["validation"]
    rows = []
    for f in sorted(root.glob("data/*/*.parquet")):
        rows += pq.read_table(
            f, columns=["index", "episode_index", "observation.state", "source.frame"]
        ).to_pylist()
    rows.sort(key=lambda r: r["index"])
    states = np.array([r["observation.state"] for r in rows])
    ids = np.array([r["episode_index"] for r in rows])
    src = np.array([r["source.frame"] for r in rows])
    xyz = tip(states)
    contacts = {
        e: int(
            np.flatnonzero((ids == e) & (src == labels[e]["visual_evidence_frame"]))[0]
        )
        for e in eps
    }
    # Medians for the two marked cap positions in this recorded layout. Scoring only.
    centers = np.stack(
        [
            np.median(
                xyz[[contacts[e] for e in eps if labels[e]["target"] == s]], axis=0
            )
            for s in ["left", "right"]
        ]
    )

    def distances(x):
        diff = x[..., None, :] - centers
        return np.linalg.norm(diff[..., :2], axis=-1), np.abs(diff[..., 2])

    xy, z = distances(xyz)
    hit = np.any((xy <= 12) & (z <= 8), axis=1)
    anchors = []
    for e in eps:
        approach = np.flatnonzero((ids == e) & (np.arange(len(ids)) <= contacts[e]))
        entry = next(i for i in approach if hit[i])
        a = max(approach[0], entry - 10)
        assert not hit[a]
        anchors.append(int(a))
    mid_eps = []
    mid_ix = []
    for e in eps:
        mask = (
            (ids == e)
            & (np.arange(len(ids)) <= contacts[e] - 10)
            & (np.abs(xyz[:, 1] - centers[:, 1].mean()) <= 16)
            & (xyz[:, 2] > 115)
        )
        candidates = np.flatnonzero(mask)
        if len(candidates):
            mid_eps.append(e)
            mid_ix.append(int(candidates[len(candidates) // 2]))
    pre, post = make_pre_post_processors(
        PI05Policy.config_class.from_pretrained(str(ck)),
        pretrained_path=str(ck),
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )
    batch = default_collate([ds[a] for a in anchors])
    truth = ["Press the " + labels[e]["target"] + " red button." for e in eps]
    assert batch["task"] == truth
    results = {
        "dataset_revision": rev,
        "episodes": eps,
        "anchors": anchors,
        "centers_mm": centers.tolist(),
        "initial_z_mm": xyz[anchors, 2].tolist(),
        "results": {},
    }
    for name, folder in [("parent", ck), ("candidate", candidate)]:
        m = PI05Policy.from_pretrained(str(folder)).eval().cuda()
        recs = []
        for seed in [478, 987, 4401, 8027, 9934, 16011, 20012, 24990]:
            for swapped in [False, True]:
                batch["task"] = (
                    truth
                    if not swapped
                    else [
                        s.replace("left", "@")
                        .replace("right", "left")
                        .replace("@", "right")
                        for s in truth
                    ]
                )
                torch.manual_seed(seed)
                with torch.no_grad():
                    raw = m.predict_action_chunk(pre(batch))
                    pred = (
                        post(raw.reshape(-1, 7))
                        .reshape(raw.shape)
                        .detach()
                        .cpu()
                        .numpy()[:, :10]
                    )
                assert np.isfinite(pred).all()
                q = states[anchors, :6].copy()
                traj = []
                for row in pred.transpose(1, 0, 2):
                    q = q + np.clip(row[:, :6] - q, -22 / 15, 22 / 15)
                    q = np.clip(
                        q, [-160, 0, 0, -90, -90, -180], [160, 180, 180, 90, 90, 180]
                    )
                    traj.append(q.copy())
                xyzp = tip(np.stack(traj, axis=1))
                px, pz = distances(xyzp)
                for i, e in enumerate(eps):
                    s = int("right" in batch["task"][i])
                    norm = np.maximum(px[i] / 12, pz[i] / 8)
                    recs.append(
                        dict(
                            seed=seed,
                            episode=e,
                            swapped=swapped,
                            requested=s,
                            any_hit=bool(norm.min() <= 1),
                            requested_hit=bool(norm[:, s].min() <= 1),
                            min_scaled_distance=float(norm.min()),
                            tip_last_mm=xyzp[i, -1].tolist(),
                        )
                    )
        results["results"][name] = recs
        midrecs = []
        mb = default_collate([ds[i] for i in mid_ix])
        for seed in [478, 987, 4401, 8027, 9934, 16011, 20012, 24990]:
            torch.manual_seed(seed)
            with torch.no_grad():
                raw = m.predict_action_chunk(pre(mb))
                pred = (
                    post(raw.reshape(-1, 7))
                    .reshape(raw.shape)
                    .detach()
                    .cpu()
                    .numpy()[:, :10]
                )
            q = states[mid_ix, :6].copy()
            for row in pred.transpose(1, 0, 2):
                q = q + np.clip(row[:, :6] - q, -22 / 15, 22 / 15)
            x = tip(q)
            for j, e in enumerate(mid_eps):
                s = int(labels[e]["target"] == "right")
                delta = x[j, 1] - centers[:, 1].mean()
                midrecs.append(
                    dict(
                        episode=e,
                        seed=seed,
                        initial_xyz=xyz[mid_ix[j]].tolist(),
                        end_xyz=x[j].tolist(),
                        left_gap=bool(abs(delta) > 16),
                        correct_side=bool((delta < 0) == s and abs(delta) > 16),
                        distance_to_nearer_cap_y=float(
                            np.abs(x[j, 1] - centers[:, 1]).min()
                        ),
                    )
                )
        results.setdefault("midline", {})[name] = midrecs
        # Approximate six-chunk replay. The encoder input follows the issued
        # bounded command. Camera views come from the closest recorded pose,
        # drawn from all eight held-out demonstrations without side labels.
        library = np.flatnonzero(np.isin(ids, eps))
        origin = np.array([np.flatnonzero(ids == e)[0] for e in eps])
        samples = {}
        multi = []
        for seed in [132, 844, 1551, 3947]:
            q = states[origin].copy()
            status = ["active"] * len(q)
            reached = [None] * len(q)
            requested = [False] * len(q)
            maxcam = np.zeros(len(q))
            for step in range(6):
                if "active" not in status:
                    break
                tool = tip(q)
                err = np.linalg.norm(tool[:, None] - xyz[library][None], axis=-1)
                joints = np.sqrt(
                    np.mean(
                        (q[:, None, :6] - states[library][None, :, :6]) ** 2, axis=-1
                    )
                )
                # 1 degree has about a 5 mm arc at half reach.
                nearest = np.argmin(err**2 + (5 * joints) ** 2, axis=1)
                selected = library[nearest]
                data = []
                for j, k in enumerate(selected):
                    if status[j] == "active":
                        maxcam[j] = max(maxcam[j], err[j, nearest[j]])
                        if (
                            err[j, nearest[j]] > 25
                            or np.max(np.abs(q[j, :6] - states[k, :6])) > 12
                        ):
                            status[j] = "outside_camera_coverage"
                    if int(k) not in samples:
                        samples[int(k)] = ds[int(k)]
                    item = dict(samples[int(k)])
                    item["observation.state"] = torch.tensor(q[j], dtype=torch.float32)
                    item["task"] = truth[j]
                    data.append(item)
                if "active" not in status:
                    break
                torch.manual_seed(seed + step)
                with torch.no_grad():
                    raw = m.predict_action_chunk(pre(default_collate(data)))
                    pred = (
                        post(raw.reshape(-1, 7))
                        .reshape(raw.shape)
                        .detach()
                        .cpu()
                        .numpy()[:, :10]
                    )
                assert np.isfinite(pred).all()
                track = []
                for row in pred.transpose(1, 0, 2):
                    q[:, :6] += np.clip(row[:, :6] - q[:, :6], -22 / 15, 22 / 15)
                    q[:, :6] = np.clip(
                        q[:, :6],
                        [-160, 0, 0, -90, -90, -180],
                        [160, 180, 180, 90, 90, 180],
                    )
                    track.append(q.copy())
                px, pz = distances(tip(np.stack(track, axis=1)))
                for j in range(len(q)):
                    if status[j] != "active":
                        continue
                    matches = np.argwhere((px[j] <= 12) & (pz[j] <= 8))
                    if len(matches):
                        action, button = matches[0]
                        reached[j] = 10 * step + int(action) + 1
                        requested[j] = bool(
                            button == int(labels[eps[j]]["target"] == "right")
                        )
                        status[j] = "entered_contact_region"
            for j, e in enumerate(eps):
                multi.append(
                    dict(
                        episode=e,
                        seed=seed,
                        status=status[j],
                        row=reached[j],
                        requested=requested[j],
                        max_camera_translation_mm=float(maxcam[j]),
                    )
                )
        results.setdefault("six_chunk_replay", {})[name] = multi
        del m
        torch.cuda.empty_cache()
    return results


@app.local_entrypoint()
def replay(path: str = ""):
    results = check.remote(path)
    local = Path("outputs") / (Path(path).name if path else "published-contact-v1")
    local.mkdir(parents=True, exist_ok=True)
    (local / "contact_limited_replay.json").write_text(json.dumps(results, indent=2))
    for k, r in results["results"].items():
        for swap in [False, True]:
            sel = [x for x in r if x["swapped"] == swap]
            print(k, swap, sum(x["any_hit"] for x in sel), "/", len(sel), flush=True)
