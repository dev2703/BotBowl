"""Local motor owner for the button start launcher. Angles are encoder degrees."""

from collections import deque
from contextlib import ExitStack
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

import numpy as np

from button_rollout import Rollout, policy_worker

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent / "build/studio"
PERIOD = 0.025
MAX_GAP = 0.18
SPEED = 22.0
RAMP = 0.50
SETTLE = 1.0
APPROACH_DEADLINE = 5.0
ARRIVAL_TOLERANCE = 5.0
STABILITY_DEG = 1.0
TRACKING_LIMIT = 3.0


def pose(value):
    q = np.asarray(value, dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("Expected seven finite encoder angles")
    return q


def target_pose():
    data = json.loads((HERE / "button_training_start.json").read_text())
    if data["unit"] != "degrees" or data["joints"] != ["J1", "J2", "J3", "J4", "J5", "J6", "gripper"]:
        raise ValueError("Training start has unexpected joint order or units")
    target = pose(data["mean_deg"])
    target[1] += 3.0  # Shoulder pitch forward and down from the training mean.
    return target


class Approach:
    def __init__(self, start, target, limits):
        self.start = pose(start).copy()
        self.target = pose(target).copy()
        self.target[6] = self.start[6]  # Position latch in native encoder degrees.
        bounds = np.array(limits, dtype=float, copy=True)
        if bounds.shape != (7, 2) or not np.isfinite(bounds).all():
            raise ValueError("Invalid rig limits")
        bounds[6, 0] = 0.0  # Current button rig was zeroed with empty, closed jaws.
        self.lower, self.upper = bounds.T
        self.reference = self.start.copy()
        self.velocity = np.zeros(7)
        self.check_bounds(self.start)
        if np.any(self.target[:6] < self.lower[:6]) or np.any(self.target[:6] > self.upper[:6]):
            raise ValueError("Button start exceeds joint limits")
        if max(abs(self.start[:6])) > 6:
            raise ValueError("Approach must begin at the supported base with empty jaws")
        self.distance = max(abs(self.target - self.start))
        # Each cosine velocity ramp covers half the distance of cruising for
        # the same time. All seven axes reach the endpoint together.
        self.duration = max(2 * RAMP, self.distance / SPEED + RAMP)
        if self.duration + SETTLE > APPROACH_DEADLINE:
            raise ValueError("Five-second approach is infeasible at the speed limit")
        self.last_stamp = None
        self.pending_dt = 0.
        self.elapsed = 0.
        self.history = deque()
        self.settled = False

    @staticmethod
    def ramp_area(t):
        return (t - RAMP / math.pi * math.sin(math.pi * t / RAMP)) / 2

    def at_start(self, q):
        return np.max(np.abs(q[:6] - self.target[:6])) <= ARRIVAL_TOLERANCE

    def check_bounds(self, q):
        if np.any(q < self.lower - 0.5) or np.any(q > self.upper + 0.5):
            raise ValueError("Measured angle outside the calibrated limits")

    def step(self, measured, dt, stamp):
        q = pose(measured)
        self.check_bounds(q)
        if not 0 < dt <= MAX_GAP:
            raise RuntimeError("Motor loop missed its deadline")
        error = abs(q - self.reference)
        # Once the endpoint has been commanded, both checks refer to the
        # stationary target. Use the arrival tolerance throughout that hold.
        limit = ARRIVAL_TOLERANCE if self.elapsed >= self.duration else TRACKING_LIMIT
        if max(error[:6]) > limit:
            joint = int(np.argmax(error[:6]))
            raise RuntimeError(f"J{joint + 1} tracking error {round(error[joint])} degrees")
        if self.settled and not self.at_start(q):
            raise RuntimeError("Arm left the verified start pose")
        # Discard scheduling delays instead of making a larger catch-up step.
        if not math.isfinite(stamp) or (self.last_stamp is not None and stamp < self.last_stamp):
            raise RuntimeError("Invalid encoder timestamp")
        self.pending_dt = min(self.pending_dt + dt, 2 * PERIOD)
        advance = 0.
        if stamp != self.last_stamp:
            if self.last_stamp is not None and stamp - self.last_stamp > MAX_GAP:
                raise RuntimeError("Gap in encoder feedback")
            advance = self.pending_dt
            self.pending_dt = 0.
            self.last_stamp = stamp
        t = min(self.elapsed + advance, self.duration)
        if t < RAMP:
            area = self.ramp_area(t)
        elif t > self.duration - RAMP:
            area = self.duration - RAMP - self.ramp_area(self.duration - t)
        else:
            area = t - RAMP / 2
        blend = area / (self.duration - RAMP)
        next_reference = self.start + blend * (self.target - self.start)
        following = abs(next_reference - q)
        if max(following[:6]) > limit:
            joint = int(np.argmax(following[:6]))
            raise RuntimeError(f"J{joint + 1} cannot follow the approach: measured {round(q[joint])}°, "
                               f"requested {round(next_reference[joint])}°, lead limit {limit:g}°")
        self.elapsed = t
        # MIT's damping term needs the derivative of the moving reference.
        # Use only actual bounded progress, and zero velocity for repeat samples
        # or a stationary endpoint. J7 has separate force-limited impedance.
        self.velocity.fill(0)
        if advance > 0 and t < self.duration:
            self.velocity[:6] = (next_reference[:6] - self.reference[:6]) / max(dt, advance)
        self.reference = next_reference
        # A measured base within 0.5 degrees of the mechanical zero is allowed;
        # never drive farther out of range from that already-measured baseline.
        if t == self.duration and self.at_start(q):
            if not self.history or stamp > self.history[-1][0]:
                self.history.append((stamp, q[:6].copy()))
            while len(self.history) > 1 and self.history[1][0] <= stamp - SETTLE:
                self.history.popleft()
            if stamp - self.history[0][0] >= SETTLE and np.ptp([v for _, v in self.history], axis=0).max() <= STABILITY_DEG:
                self.settled = True
        else:
            self.history.clear()
        return self.reference.tolist()


def samples(driver, cameras):
    if driver.error:
        raise RuntimeError(driver.error)
    angles, fresh, stamp = driver.read_sample()
    if not fresh:
        raise TimeoutError("Seven-axis encoder feedback is stale")
    frames = {view: cam.fresh() for view, cam in cameras.items()}
    if not all(frames.values()):
        raise TimeoutError("Waiting for both camera frames")
    driver.camera_stamp = min(frame[0] for frame in frames.values()) / 1e9
    if not driver.camera_ok():
        raise TimeoutError("Camera feedback exceeded 200 ms")
    return pose(angles), stamp, frames


def matched(driver, frames):
    stamps = [frame[0] / 1e9 for frame in frames.values()]
    if max(stamps) - min(stamps) > 0.067:
        return None
    states = [driver.before(stamp) for stamp in stamps]
    if any(s is None for s in states):
        return None
    positions = [pose([joint["position_deg"] for joint in state]) for state in states]
    if max(abs(positions[0][:6] - positions[1][:6])) > STABILITY_DEG:
        return None
    return positions[stamps.index(max(stamps))]


def request_prediction(python, button, directory, frames, angles, gripper_hold_deg, deployment):
    for name, frame in frames.items():
        (directory / (name + ".jpg")).write_bytes(frame[2])
    (directory / "state.json").write_text(json.dumps({"measured_deg": angles.tolist(),
                                                     "gripper_hold_deg": float(gripper_hold_deg)}))
    env = os.environ.copy()
    for key in ("DYLD_LIBRARY_PATH", "CLOVE_REAL_PCBUSB", "PYTHONPATH"):
        env.pop(key, None)
    return subprocess.Popen([python, str(HERE / "start_buttons.py"), "--snapshot", str(directory),
                             "--button", button, "--deployment", deployment], env=env, stdin=subprocess.DEVNULL,
                            start_new_session=True)


def wait_ready(driver, cameras):
    deadline = time.monotonic() + 12
    last_error = "waiting for sensors"
    while time.monotonic() < deadline:
        try:
            q, _, frames = samples(driver, cameras)
            if matched(driver, frames) is not None:
                return q
            last_error = "waiting for camera-aligned encoder feedback"
        except TimeoutError as exc:
            last_error = str(exc)
        time.sleep(PERIOD)
    raise TimeoutError(last_error)


def ready_health(driver):
    health = driver.motor_health()
    if (not health["all_running"] or health["trip"] or health["temperature_warning_motors"]
            or not driver.recorder.status()["healthy"]):
        raise RuntimeError(f"Motor protection or recording fault: {health}")


def open_with_feedback(make_driver, cameras):
    for attempt in range(2):
        driver = make_driver()
        try:
            return driver, wait_ready(driver, cameras)
        except BaseException as exc:
            calibration_error = driver.error == "ValueError('CAN clock calibration requires a prompt, fresh register reply')"
            driver.close()
            if attempt or not calibration_error or not isinstance(exc, RuntimeError):
                raise
            print("Initial CAN clock sample rejected. Reopening once before motor enable.", flush=True)


def cancel_velocity(driver, plan):
    # A stationary, low-gain hold is valid only with current, healthy feedback.
    # Never use an old position to recover from a CAN or motor fault.
    if not driver.commands_ready or driver.error:
        return
    measured, fresh, stamp = driver.read_sample()
    if not fresh or not 0 <= time.monotonic() - stamp <= MAX_GAP:
        return
    ready_health(driver)
    q = pose(measured)
    plan.check_bounds(q)
    hold = q.copy()
    hold[6] = plan.start[6]
    driver.send(hold.tolist(), low_gain=True, velocity_deg_s=[0.] * 7)


def await_supported_release():
    while True:
        try:
            if input().strip().lower() == "release":
                return
        except KeyboardInterrupt:
            print("Support the arm, then type release.", file=sys.stderr)
        except EOFError:
            raise RuntimeError("Terminal lost with possible motor power. Support the arm and "
                               "use the physical power cutoff. The armed latch is retained.") from None


def run_powered(driver, cameras, plan, mode, python, directory, interrupted, deployment=None, worker=None, continuous=False):
    prediction = None
    announced = False
    rollout = None
    command_attempted = False
    try:
        print("Starting five-second powered approach. Ctrl-C stops further targets. Keep the physical stop in reach.", flush=True)
        if interrupted.is_set():
            raise KeyboardInterrupt
        if worker is not None and worker.poll() is not None:
            raise RuntimeError("Dreamscale worker disconnected before motor enable")
        driver.arm(plan.start.tolist())
        last = time.monotonic() - PERIOD
        deadline = time.monotonic() + APPROACH_DEADLINE
        while True:
            if interrupted.is_set():
                raise KeyboardInterrupt
            q, stamp, frames = samples(driver, cameras)
            ready_health(driver)
            now = time.monotonic()
            if not announced and now >= deadline:
                if plan.settled:
                    reason = "arm settled; camera-aligned pose was not verified"
                else:
                    error = np.abs(q[:6] - plan.target[:6])
                    j = int(np.argmax(error))
                    reason = (f"settling incomplete; J{j + 1} measured {round(q[j])}°, "
                              f"target {round(plan.target[j])}°")
                raise TimeoutError(f"Five-second approach deadline expired: {reason}")
            if rollout is None:
                if worker is not None and worker.poll() is not None:
                    raise RuntimeError("Dreamscale worker disconnected during approach")
                reference = plan.step(q, now - last, stamp)
                velocity = plan.velocity
            else:
                completed = rollout.completed
                reference = rollout.step(q, stamp, frames, now, lambda f: matched(driver, f))
                velocity = rollout.velocity
            last = now
            if interrupted.is_set():
                raise KeyboardInterrupt
            if not 0 <= time.monotonic() - stamp <= MAX_GAP:
                raise TimeoutError("Encoder sample expired before sending target")
            # Mark the attempt before I/O: some axes may receive a partial send.
            command_attempted = True
            driver.send(list(reference), low_gain=True, velocity_deg_s=velocity.tolist())
            if rollout is not None and rollout.completed != completed:
                rollout.after = time.monotonic()
                if rollout.finished:
                    (directory / "close").touch()
                    print("Six-chunk limit reached. Holding final pose. Support arm, then type release.", flush=True)
            if not announced and plan.settled:
                observed = matched(driver, frames)
                if (time.monotonic() < deadline and observed is not None and max(abs(observed[:6] - q[:6])) <= STABILITY_DEG
                        and plan.at_start(observed)):
                    print("Holding verified start:", list(map(round, q)), flush=True)
                    print("Support the arm, then type release and press Enter to disable torque.", flush=True)
                    announced = True
                    if worker is not None:
                        rollout = Rollout(plan, directory, worker, now, SPEED, PERIOD, MAX_GAP, TRACKING_LIMIT, continuous)
                    elif mode != "hold":
                        prediction = request_prediction(python, mode, directory, frames, observed, plan.start[6], deployment)
            if prediction is not None and prediction.poll() is not None:
                if prediction.returncode:
                    print("Dreamscale prediction failed; holding at the start.", file=sys.stderr)
                prediction = None
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line:
                    raise RuntimeError("Operator terminal disconnected")
                if line.strip().lower() == "release":
                    driver.disarm()
                    return
            time.sleep(max(0, PERIOD - (time.monotonic() - now)))
    except (Exception, KeyboardInterrupt) as exc:
        if driver.enabled:
            if command_attempted:
                try:
                    cancel_velocity(driver, plan)
                except Exception as hold_error:
                    print(f"Stationary hold unconfirmed: {hold_error}", file=sys.stderr)
            print(f"Motion stopped ({str(exc) or 'interrupt'}). No further position targets. "
                  "The arm may lose support. Support it, then type release to disable torque.", file=sys.stderr)
            await_supported_release()
            driver.disarm()
            print("All seven motors acknowledged torque off.", flush=True)
        raise
    finally:
        if prediction is not None and prediction.poll() is None:
            prediction.terminate()
            try:
                prediction.wait(timeout=2)
            except subprocess.TimeoutExpired:
                prediction.kill()
                prediction.wait()


def acquire(stack, path):
    lock = stack.enter_context(path.open("a"))
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(f"Another controller owns the hardware ({path})") from None


def check_rig(runtime):
    import yaml
    from training.hardware.mac_motor_math import Gravity

    rig = Path(os.environ.get("BOTBOWL_RIG", Path.home() / "b601 RS"))
    sdk = rig / "reBotArm_control_py"
    config = sdk / "config"
    selected = yaml.safe_load((config / "rebotarm.yaml").read_text())
    if selected.get("hardware_yaml") != "rebotarm_rs.yaml":
        raise ValueError("The recording rig must be configured for the RS arm")
    current = yaml.safe_load((config / "rebotarm_rs.yaml").read_text())
    native = yaml.safe_load((runtime / "hardware-mac.yaml").read_text())
    if (current["joints"] != native["joints"] or current["groups"] != native["groups"] or
            current["gravity_compensation"]["profiles"]["basic"] != native["gravity_compensation"]["profiles"]["basic"]):
        raise ValueError("Button rig motor map, gains or gravity profile differs from the Mac driver")
    urdf = (sdk / current["urdf_path"]).read_bytes()
    if hashlib.sha256(urdf).digest() != hashlib.sha256((runtime / "ReBot_Arm_RS.urdf").read_bytes()).digest():
        raise ValueError("Button rig dynamics model differs from the Mac driver")
    torque = np.asarray(Gravity(runtime)(np.zeros(6)))
    if torque.shape != (6,) or not np.isfinite(torque).all():
        raise ValueError("Gravity model failed preflight")


def main(python, mode, deployment=None, execution=None):
    if execution is not None and (execution not in ("--execute", "--continuous") or mode not in ("left", "right")):
        raise ValueError("Invalid policy execution mode")
    if mode not in ("check", "hold", "left", "right"):
        raise ValueError("Unknown approach mode")
    if mode in ("left", "right") and not deployment:
        raise ValueError("Use start_buttons.py to resolve the deployment before motion")
    if mode != "check" and not sys.stdin.isatty():
        raise ValueError("Interactive operator terminal required")
    from training.hardware.mac_local_owner import ROOT, native_imports
    native_imports()
    check_rig(ROOT)
    from flight_recorder import FlightRecorder
    from mac_motor_driver import MacDriver
    sys.path.insert(0, str(HERE.parent / "studio"))
    from hardware import CAMERAS, Camera
    if len(set(CAMERAS.values())) != 2:
        raise ValueError("The wrist and side camera IDs must differ")
    with ExitStack() as stack:
        acquire(stack, BUILD / "hardware.lock")
        acquire(stack, ROOT / "hardware.lock")
        directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        recorder = FlightRecorder(BUILD / "button-runs", uuid.uuid4().hex, {"mode": mode})
        stack.callback(recorder.close)
        cameras = {}
        for view, device in CAMERAS.items():
            cam = cameras[view] = Camera(BUILD / "camera", device)
            threading.Thread(target=cam.run, daemon=True).start()
            stack.callback(cam.close)
        driver, start = open_with_feedback(lambda: MacDriver(ROOT, recorder, allow_motion=mode != "check"), cameras)
        stack.callback(lambda: None if driver.enabled else driver.close())
        if mode == "check":
            states = driver.motor_health()["states"]
            print("Reported motor modes (0 = disabled, 2 = running):", {
                s["motor_id"]: s.get("mode") if s.get("fresh") else "unknown"
                for s in states
            }, flush=True)
        plan = Approach(start, target_pose(), driver.config["joint_limits_deg"])
        print(f"Measured {list(map(round, start))}\nTarget   {list(map(round, plan.target))}\n"
              f"Gripper fixed at startup angle {round(plan.start[6])}°. "
              f"Motion profile {plan.duration:.2f} s, peak ≤{SPEED:g} deg/s. "
              f"Arrival tolerance {ARRIVAL_TOLERANCE:g}° per arm joint; deadline {APPROACH_DEADLINE:g} s.")
        if mode != "check":
            worker = None
            if execution:
                description = "Continuous execution" if execution == "--continuous" else "Six-chunk execution"
                print(f"Connecting to Dreamscale with torque off. {description} starts after approach.", flush=True)
                worker = stack.enter_context(policy_worker(python, directory, mode, deployment, plan.start[6]))
            # Measure stability over the final half-second, including any jaw drift.
            baseline, _, _ = samples(driver, cameras)
            for _ in range(10):
                time.sleep(0.05)
                q, _, _ = samples(driver, cameras)
                delta = abs(q - baseline)
                j = int(np.argmax(delta))
                if delta[j] > STABILITY_DEG:
                    raise ValueError(f"J{j + 1} moved during preflight: {baseline[j]:.1f}° to {q[j]:.1f}°")
            if abs(q[6] - start[6]) > STABILITY_DEG:
                raise ValueError(f"J7 moved from its startup pin {start[6]:.1f}° to {q[6]:.1f}° during preflight")
            # Revalidate base and trajectory from the current pose after cloud allocation.
            launch_pose = q.copy()
            launch_pose[6] = start[6]
            plan = Approach(launch_pose, target_pose(), driver.config["joint_limits_deg"])
            interrupted = threading.Event()
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(sig, lambda signum, frame: interrupted.set())
            run_powered(driver, cameras, plan, mode, python, directory, interrupted, deployment, worker, execution == "--continuous")
            print("All seven motors acknowledged torque off.")


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except (KeyboardInterrupt, RuntimeError, OSError, ValueError) as exc:
        sys.exit(str(exc) or "Interrupted")
