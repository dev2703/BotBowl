"""Regression checks for dropped RS position replies, without opening a CAN bus."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from motorbridge.errors import CallError

from hardware import Arm

TIMEOUT = "parameter 0x7019 not received within 60ms for host_id 0xFD"
RECONNECT = (
    "robstride_get_param_f32_host_id failed: pcan reconnect failed after 3 attempts"
)


def wait_until(predicate):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for hardware worker")


class EncoderRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.arm = Arm()
        self.motors = [Mock() for _ in range(7)]
        for index, motor in enumerate(self.motors, 1):
            motor.robstride_ping_host_id.return_value = (index, 254)
            motor.robstride_get_param_f32_host_id.return_value = 0.01 * index
        self.arm.motors = self.motors
        self.encoder = self.motors[2].robstride_get_param_f32_host_id

    def test_one_timeout_retries_only_missing_joint(self):
        self.encoder.side_effect = [CallError(TIMEOUT), 0.03]
        np.testing.assert_allclose(self.arm.read(), np.arange(1, 8) / 100)
        self.assertEqual(self.encoder.call_count, 2)
        self.assertEqual(self.motors[0].robstride_get_param_f32_host_id.call_count, 1)

    def test_other_bus_errors_propagate(self):
        self.encoder.side_effect = CallError("bus closed")
        with self.assertRaisesRegex(CallError, "bus closed"):
            self.arm.read()
        self.assertEqual(self.encoder.call_count, 1)

    def test_startup_rechecks_only_missing_identities(self):
        for joint in (1, 7):
            self.motors[joint - 1].robstride_ping_host_id.side_effect = [
                CallError(f"ping {joint} timed out for host_id 0xFD"),
                (joint, 254),
            ]
        with patch.object(self.arm.stopping, "wait") as wait:
            self.arm.wait_for_motors()
        wait.assert_called_once_with(1)
        self.assertIn("J1, J7", self.arm.error)
        for joint, motor in enumerate(self.motors, 1):
            self.assertEqual(
                motor.robstride_ping_host_id.call_count, 2 if joint in (1, 7) else 1
            )
            motor.enable.assert_not_called()
            motor.send_mit.assert_not_called()

    def test_wrong_motor_identity_halts_startup(self):
        self.motors[0].robstride_ping_host_id.return_value = (3, 254)
        with self.assertRaisesRegex(RuntimeError, "Unexpected CAN ID for J1"):
            self.arm.wait_for_motors()

    def test_failed_idle_connection_drops_queued_enable_and_allows_reopen(self):
        bus = Mock()
        bus.add_robstride_motor.side_effect = self.motors
        queued = []

        def read_encoder(*args):
            if self.arm.latest is None:
                return 0.03
            queued.append(self.arm.request(True))
            raise CallError(RECONNECT)

        self.encoder.side_effect = read_encoder
        with patch("hardware.Controller", return_value=bus):
            self.assertTrue(self.arm.run_connection())
        self.assertIsNone(self.arm.latest)
        with self.assertRaisesRegex(RuntimeError, "XCAN unavailable"):
            queued[0].result(timeout=0)
        with self.assertRaisesRegex(RuntimeError, "XCAN unavailable"):
            self.arm.request(True).result(timeout=0)
        bus.close_bus.assert_called_once()
        bus.close.assert_called_once()
        for motor in self.motors:
            motor.close.assert_called_once()
            motor.enable.assert_not_called()

    def test_open_failure_releases_controller(self):
        bus = Mock()
        bus.add_robstride_motor.side_effect = CallError(
            "PCAN initialize failed: PCAN_ERROR_INITIALIZE"
        )
        with patch("hardware.Controller", return_value=bus):
            self.assertTrue(self.arm.run_connection())
        bus.close.assert_called_once()
        self.assertIsNone(self.arm.latest)

    def test_worker_publishes_fresh_angles_after_adapter_returns(self):
        offline, online = Mock(), Mock()
        offline.add_robstride_motor.side_effect = CallError("PCAN_ERROR_INITIALIZE")
        online.add_robstride_motor.side_effect = self.motors
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "reBotArm_control_py/config"
            config.mkdir(parents=True)
            (config / "rebotarm.yaml").write_text("hardware_yaml: rebotarm_rs.yaml")
            with (
                patch.dict(os.environ, BOTBOWL_RIG=tmp),
                patch.dict(sys.modules, rebot_common=Mock()),
                patch("hardware.Controller", side_effect=[offline, online]),
            ):
                self.arm.thread.start()
                try:
                    wait_until(lambda: self.arm.latest and self.arm.error is None)
                    self.assertEqual(len(self.arm.latest[1]), 7)
                    self.assertFalse(self.arm.gravity)
                    offline.close.assert_called_once()
                    for motor in self.motors:
                        motor.robstride_ping_host_id.assert_called_once()
                        motor.enable.assert_not_called()
                        motor.send_mit.assert_not_called()
                finally:
                    self.arm.stopping.set()
                    self.arm.thread.join(2)

    def test_powered_reconnect_failure_stays_stopped(self):
        bus = Mock()
        bus.add_robstride_motor.side_effect = self.motors
        self.arm.gravity = True
        self.encoder.side_effect = CallError(RECONNECT)
        with patch("hardware.Controller", return_value=bus):
            self.assertFalse(self.arm.run_connection())
        for motor in self.motors[:6]:
            motor.disable.assert_called_once()
            motor.enable.assert_not_called()
        self.assertIn(RECONNECT, self.arm.error)
        self.assertFalse(self.arm.gravity)

    def test_idle_recovers_and_powered_fault_disarms(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "reBotArm_control_py/config"
            config.mkdir(parents=True)
            (config / "rebotarm.yaml").write_text("hardware_yaml: rebotarm_rs.yaml")
            bus = Mock()
            bus.add_robstride_motor.side_effect = self.motors
            teaching = Mock()
            teaching.Gravity.return_value = lambda q: np.zeros(6)
            with (
                patch.dict(os.environ, BOTBOWL_RIG=tmp),
                patch.dict(sys.modules, rebot_common=teaching),
                patch("hardware.Controller", return_value=bus),
            ):
                self.arm.thread.start()
                try:
                    wait_until(lambda: self.arm.latest is not None)
                    self.encoder.side_effect = CallError(TIMEOUT)
                    wait_until(lambda: self.arm.error and "J3" in self.arm.error)
                    self.assertIsNone(self.arm.latest)
                    for motor in self.motors:
                        motor.enable.assert_not_called()
                        motor.send_mit.assert_not_called()
                    self.encoder.side_effect = None
                    wait_until(lambda: self.arm.latest and self.arm.error is None)
                    self.arm.request(True).result(2)
                    self.encoder.side_effect = CallError(TIMEOUT)
                    self.arm.thread.join(2)
                    self.assertFalse(self.arm.thread.is_alive())
                    self.assertFalse(self.arm.gravity)
                    self.assertIsNone(self.arm.latest)
                    self.assertIn("J3", self.arm.error)
                    for motor in self.motors[:6]:
                        self.assertEqual(motor.enable.call_count, 1)
                        self.assertEqual(motor.disable.call_count, 2)
                finally:
                    self.arm.stopping.set()
                    self.arm.thread.join(2)


if __name__ == "__main__":
    unittest.main()
