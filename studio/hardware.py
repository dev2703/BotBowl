"""One CAN owner. The UI reads snapshots and never sends joint targets."""

import math
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

from motorbridge.core import Controller
from motorbridge.errors import CallError
from motorbridge.models import Mode
import numpy as np

CAMERAS = {
    "wrist": os.getenv("BOTBOWL_WRIST_ID", "0x21200000bda5844"),
    "side": os.getenv("BOTBOWL_SIDE_ID", "0x1100000bda5844"),
}


class Camera:
    def __init__(self, binary, device):
        self.binary, self.device = binary, device
        self.latest = None
        self.error = "Connecting"
        self.process = None

    def run(self):
        try:
            self.process = subprocess.Popen(
                [self.binary, self.device], stdout=subprocess.PIPE
            )
            stream = self.process.stdout
            for header in stream:
                stamp, seq, length = map(int, header.split())
                if not 0 < length <= 8_000_000:
                    raise ValueError("Invalid JPEG length")
                data = stream.read(length)
                if len(data) != length:
                    break
                self.latest = (stamp, seq, data)
                self.error = None
            self.error = "Camera disconnected"
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.close()

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=3)

    def fresh(self):
        frame = self.latest
        return (
            frame
            if frame and 0 <= time.monotonic_ns() - frame[0] < 350_000_000
            else None
        )


class Arm:
    def __init__(self):
        self.latest = None
        self.gravity = False
        self.error = None
        self.requests = queue.Queue()
        self.request_lock = threading.Lock()
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def request(self, enable):
        future = Future()
        with self.request_lock:
            if self.latest is None or self.error or self.stopping.is_set():
                future.set_exception(RuntimeError(self.error or "Arm is offline"))
            else:
                self.requests.put((enable, future))
        return future

    def wait_for_motors(self):
        missing = dict(enumerate(self.motors, start=1))
        while missing and not self.stopping.is_set():
            for joint, motor in list(missing.items()):
                if self.stopping.is_set():
                    return
                try:
                    device_id, _ = motor.robstride_ping_host_id(0xFD, 400)
                except CallError as exc:
                    if f"ping {joint} timed out for host_id 0xFD" not in str(exc):
                        raise
                    continue
                if device_id != joint:
                    raise RuntimeError(f"Unexpected CAN ID for J{joint}")
                del missing[joint]
            if missing:
                joints = ", ".join(f"J{joint}" for joint in missing)
                self.error = f"No CAN identity reply from {joints}. Check arm power and the CAN cable. Retrying with torque off."
                self.stopping.wait(1)

    def read(self):
        # Keep retries inside the original feedback deadlines. A partial sweep
        # is neither a training observation nor an input to gravity control.
        deadline = time.monotonic() + 0.180
        values = []
        for joint, motor in enumerate(self.motors, start=1):
            joint_deadline = min(
                deadline, time.monotonic() + (0.060 if self.gravity else 0.120)
            )
            attempt_ms = 30 if self.gravity else 60
            for _ in range(2):
                remaining_ms = int((joint_deadline - time.monotonic()) * 1000)
                if remaining_ms < 1:
                    break
                try:
                    value = motor.robstride_get_param_f32_host_id(
                        0x7019, 0xFD, min(attempt_ms, remaining_ms)
                    )
                except CallError as exc:
                    if "parameter 0x7019 not received within" not in str(exc):
                        raise
                    continue
                if time.monotonic() <= joint_deadline:
                    values.append(value)
                break
            if len(values) != joint:
                raise TimeoutError(
                    f"J{joint} encoder feedback timed out (0x7019, host 0xFD)"
                )
        q = np.array(values)
        if not np.isfinite(q).all():
            raise RuntimeError("Invalid encoder reading")
        return q

    def disable(self):
        errors = []
        for motor in self.motors[:6]:
            try:
                motor.disable()
            except Exception as exc:
                errors.append(str(exc))
        self.gravity = False
        if errors:
            raise RuntimeError("Torque-off unconfirmed: " + ", ".join(errors))

    def change(self, enabled):
        if enabled == self.gravity:
            return
        if not enabled:
            self.disable()
            return
        q = self.read()
        torque = self.model(q[:6])
        if not np.isfinite(torque).all():
            raise RuntimeError("Invalid gravity model output")
        self.gravity = True  # Any partial enable must go through torque-off cleanup.
        for i, motor in enumerate(self.motors[:6]):
            motor.disable()
            motor.ensure_mode(Mode.MIT)
            motor.send_mit(float(q[i]), 0, 0, 0.2, 0)
            motor.enable()
        self.blend_start = time.monotonic()

    def run(self):
        try:
            # Use the gravity model and per-axis scale from this rig's teaching installation.
            rig = Path(os.environ["BOTBOWL_RIG"]).resolve()
            sys.path.insert(0, str(rig / "scripts"))
            # rebot_common changes cwd on import. All application paths are absolute.
            from rebot_common import Gravity
            import yaml

            config_dir = rig / "reBotArm_control_py" / "config"
            selection = yaml.safe_load((config_dir / "rebotarm.yaml").read_text())
            if selection.get("hardware_yaml") != "rebotarm_rs.yaml":
                raise RuntimeError(
                    "Select the RS model in the teaching SDK configuration"
                )
            self.model = Gravity("basic")
            while not self.stopping.is_set():
                if not self.run_connection():
                    break
                self.stopping.wait(2)
        except Exception as exc:
            self.error = str(exc)

    def run_connection(self):
        ctrl = None
        self.motors = []
        pending = None
        retry = False
        try:
            ctrl = Controller("can0")
            for joint in range(1, 8):
                motor = ctrl.add_robstride_motor(
                    joint, 0xFD, "rs-06" if joint <= 3 else "rs-00"
                )
                self.motors.append(motor)
            self.wait_for_motors()
            # Soft teaching gains used by the Mac recorder. J7 is measured passively.
            kp = (3, 3, 3, 2, 1, 1)
            kd = (0.6, 0.6, 0.6, 0.4, 0.25, 0.25)
            last_tick = time.monotonic()
            while not self.stopping.is_set():
                started = time.monotonic()
                if self.gravity and started - last_tick > 0.25:
                    raise RuntimeError("Gravity loop missed its feedback deadline")
                last_tick = started
                try:
                    wanted, pending = self.requests.get_nowait()
                except queue.Empty:
                    pass
                else:
                    try:
                        self.change(wanted)
                    except TimeoutError as exc:
                        if self.gravity:
                            raise
                        pending.set_exception(RuntimeError(str(exc)))
                        pending = None
                        self.latest = None
                        self.error = f"{exc}. Retrying with torque off."
                        continue
                    pending.set_result(None)
                    pending = None
                    last_tick = time.monotonic()
                begin = time.monotonic_ns()
                try:
                    q = self.read()
                    end = time.monotonic_ns()
                    if end - begin > 180_000_000:
                        raise TimeoutError("Encoder sweep exceeded 180 ms")
                except TimeoutError as exc:
                    self.latest = None
                    if self.gravity:
                        raise
                    self.error = f"{exc}. Retrying with torque off."
                    self.stopping.wait(0.4)
                    continue
                if self.gravity:
                    torque = self.model(q[:6])
                    if not np.isfinite(torque).all():
                        raise RuntimeError("Invalid gravity torque")
                    ramp = min(1.0, (time.monotonic() - self.blend_start) / 0.5)
                    for i, motor in enumerate(self.motors[:6]):
                        motor.send_mit(
                            float(q[i]), 0, kp[i], kd[i], float(torque[i]) * ramp
                        )
                # Quantize only the snapshot exported to the recorder, never the control inputs.
                self.latest = (
                    (begin + end) // 2,
                    [round(math.degrees(x), 1) + 0.0 for x in q],
                )
                self.error = None
                self.stopping.wait(
                    max(
                        0,
                        (0.015 if self.gravity else 0.045)
                        - (time.monotonic() - started),
                    )
                )
        except Exception as exc:
            self.error = str(exc)
            if isinstance(exc, CallError) and not self.gravity:
                reason = str(exc).lower()
                retry = any(
                    detail in reason
                    for detail in (
                        "pcan reconnect failed",
                        "pcan_error_initialize",
                        "pcan_error_illhw",
                        "pcan_error_nodriver",
                    )
                )
                if retry:
                    self.error = f"XCAN unavailable. Retrying the USB connection with torque off. ({exc})"
        finally:
            # No command from a lost connection may run after a reconnect.
            with self.request_lock:
                self.latest = None
                while not self.requests.empty():
                    _, future = self.requests.get_nowait()
                    future.set_exception(RuntimeError(self.error or "Arm stopped"))
            if self.gravity:
                try:
                    self.disable()
                except Exception as exc:
                    self.error = f"{self.error or ''} {exc}".strip()
            try:
                for motor in self.motors:
                    motor.close()
                if ctrl is not None and self.motors:
                    ctrl.close_bus()
            except Exception as exc:
                retry = False
                self.error = f"{self.error or ''} Closing CAN failed: {exc}".strip()
            finally:
                try:
                    if ctrl is not None:
                        ctrl.close()
                finally:
                    if pending is not None and not pending.done():
                        pending.set_exception(RuntimeError(self.error or "Arm stopped"))
        return retry
