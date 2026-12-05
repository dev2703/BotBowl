"""One supervised B601 button attempt. All command values are absolute encoder degrees."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HZ = 15
ROWS = 10
MAX_CHUNKS = 6
MAX_OBSERVATION_AGE = 1.15
REPLY_TIMEOUT = 5.0


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


@contextmanager
def policy_worker(python, directory, button, deployment, gripper):
    """Wait for a usable cloud session on the supported base, before motor enable."""
    env = os.environ.copy()
    for key in ("DYLD_LIBRARY_PATH", "CLOVE_REAL_PCBUSB", "PYTHONPATH"):
        env.pop(key, None)
    script = Path(__file__).with_name("start_buttons.py")
    proc = subprocess.Popen([python, "-u", str(script), "--worker", str(directory),
                             "--button", button, "--deployment", deployment, "--pin", str(gripper)],
                            env=env, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        while not (directory / "ready").exists():
            if proc.poll() is not None:
                raise RuntimeError("Dreamscale worker exited before motor enable")
            time.sleep(.05)
        yield proc
    finally:
        (directory / "close").touch()
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def serve(directory, button, deployment, gripper):
    # This process has the Dreamscale SDK and no hardware handles.
    from PIL import Image
    from dreamscale_buttons import connect

    parent = os.getppid()
    with connect(deployment, gripper_hold_deg=gripper) as policy:
        if policy.chunk_size != ROWS:
            raise RuntimeError(f"Expected {ROWS} actions per chunk, received {policy.chunk_size}")
        (directory / "ready").touch()
        seq = 0
        while not (directory / "close").exists() and os.getppid() == parent:
            request = directory / f"obs-{seq}.json"
            if not request.exists():
                time.sleep(.01)
                continue
            angles = json.loads(request.read_text())
            images = {}
            for view in ("side", "wrist"):
                with Image.open(directory / f"{seq}-{view}.jpg") as image:
                    images[view + "_rgb"] = np.asarray(image.convert("RGB"))
                (directory / f"{seq}-{view}.jpg").unlink()
            request.unlink()
            actions = policy.predict(**images, state_deg=angles, button=button, allow_missing_axes=True)
            # A missing axis is carried as JSON null. The motor owner knows the
            # previous bounded reference and can hold that axis at the right row.
            values = np.where(np.isfinite(actions), actions, None)
            write_json(directory / f"actions-{seq}.json", values.tolist())
            seq += 1


class Rollout:
    """Single outstanding observation. Hold between chunks and after one attempt."""
    def __init__(self, plan, directory, worker, now, speed, period, max_gap, tracking_limit, continuous=False):
        self.plan = plan
        self.directory = directory
        self.worker = worker
        self.speed = speed
        self.period = period
        self.max_gap = max_gap
        self.tracking_limit = tracking_limit
        self.reference = plan.reference.copy()
        self.velocity = np.zeros(7)
        self.last_tick = self.after = now
        self.last_stamp = None
        self.seq = 0
        self.continuous = continuous
        self.completed = 0
        self.stale = 0
        self.observed = None
        self.path = None
        self.elapsed = 0.

    def submit(self, frames, observed, now):
        self.observation_time = min(frame[0] for frame in frames.values()) / 1e9
        self.observed = observed.copy()
        for view, frame in frames.items():
            (self.directory / f"{self.seq}-{view}.jpg").write_bytes(frame[2])
        write_json(self.directory / f"obs-{self.seq}.json", observed.tolist())
        self.sent = now

    @property
    def finished(self):
        return not self.continuous and self.completed == MAX_CHUNKS

    def receive(self, q, now):
        if now - self.sent > REPLY_TIMEOUT:
            raise TimeoutError("Dreamscale prediction timed out")
        reply = self.directory / f"actions-{self.seq}.json"
        if not reply.exists():
            return
        payload = reply.read_text()
        reply.unlink()
        self.seq += 1
        age = now - self.observation_time
        if not 0 <= age <= MAX_OBSERVATION_AGE or max(abs(q[:6] - self.observed[:6])) > 1.:
            self.observed = None
            self.after = now
            self.stale += 1
            if self.stale >= 2:
                raise RuntimeError("Two predictions missed their observation freshness or pose window")
            print("Discarded stale prediction; requesting a fresh observation.", flush=True)
            return
        actions = np.asarray(json.loads(payload), dtype=float)
        if actions.shape != (ROWS, 7):
            raise ValueError(f"Expected a {ROWS} by 7 Dreamscale action chunk, received {actions.shape}")
        # Independent joint and slew limits define a box. Projecting onto each
        # interval gives the closest feasible row in squared encoder degrees.
        self.path = [self.reference.copy()]
        clamped = held = 0
        max_step = self.speed / HZ
        for row in actions[:, :6]:
            prev = self.path[-1][:6]
            lower = np.maximum(self.plan.lower[:6], prev - max_step)
            upper = np.minimum(self.plan.upper[:6], prev + max_step)
            if np.any(lower > upper):
                raise RuntimeError("Current reference has no reachable in-limit command")
            finite = np.isfinite(row)
            bounded = np.clip(np.where(finite, row, prev), lower, upper)
            held += int(np.count_nonzero(~finite))
            clamped += int(np.count_nonzero(finite & (row != bounded)))
            self.path.append(np.r_[bounded, self.plan.start[6]])
        self.elapsed = 0.
        self.observed = None
        self.stale = 0
        total = "" if self.continuous else f"/{MAX_CHUNKS}"
        print(f"Executing chunk {self.completed + 1}{total} "
              f"({clamped} joint values clamped, {held} missing values held).", flush=True)

    def step(self, q, stamp, frames, now, match):
        dt = now - self.last_tick
        self.last_tick = now
        if not 0 < dt <= self.max_gap or not 0 <= now - stamp <= self.max_gap:
            raise TimeoutError("Policy control or encoder feedback missed its deadline")
        if self.last_stamp is not None and stamp < self.last_stamp:
            raise ValueError("Policy encoder timestamp moved backwards")
        fresh = stamp != self.last_stamp
        self.last_stamp = stamp
        self.plan.check_bounds(q)
        self.velocity.fill(0.)
        if not self.finished and self.worker.poll() is not None:
            raise RuntimeError("Dreamscale worker disconnected")
        # The stationary approach allows up to five degrees of static tracking
        # error. Enforce the tighter motion limit before sending a moving target.
        if max(abs(self.reference[:6] - q[:6])) > 5.:
            raise RuntimeError("Policy hold tracking error")
        if self.finished:
            return self.reference
        if self.path is None:
            if self.observed is not None:
                self.receive(q, now)
            elif fresh and stamp > self.after and min(frame[0] for frame in frames.values()) / 1e9 > self.after:
                observed = match(frames)
                if observed is not None and max(abs(observed[:6] - q[:6])) <= 1.:
                    self.submit(frames, observed, now)
            if self.path is None and self.observed is None and now - self.after > REPLY_TIMEOUT:
                raise TimeoutError("No fresh camera-aligned pose for the policy")
            return self.reference
        if not fresh:
            return self.reference
        self.elapsed = min(ROWS / HZ, self.elapsed + min(dt, 2 * self.period))
        phase = min(ROWS, self.elapsed * HZ)
        i = min(math.floor(phase), ROWS - 1)
        p = self.path[i] + (phase - i) * (self.path[i + 1] - self.path[i])
        # Feedback can lag behind the planned rows. Clip again against this
        # tick's measured lead and the last target actually sent to the driver.
        prev = self.reference[:6]
        max_step = self.speed * min(dt, 2 * self.period)
        lower = np.maximum(prev - max_step, q[:6] - self.tracking_limit)
        upper = np.minimum(prev + max_step, q[:6] + self.tracking_limit)
        if np.any(lower > upper):
            raise RuntimeError("Measured tracking error leaves no reachable policy target")
        p[:6] = np.clip(p[:6], lower, upper)
        if phase < ROWS:
            self.velocity[:6] = (p[:6] - self.reference[:6]) / dt
        self.reference = p
        if phase == ROWS:
            self.completed += 1
            self.path = None
            self.after = now
        return self.reference
