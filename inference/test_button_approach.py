"""Exercise the powered launch path with a simulated clock and seven encoders."""
import contextlib
import io
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import button_approach as rig

BASE = np.array([4.5, -.4, -.1, 0, -.1, 1.3, 13.6])
LIMITS = [[-160, 160], [0, 180], [0, 180], [-90, 90], [-90, 90], [-180, 180], [0, 345]]


class ApproachTest(unittest.TestCase):
    def test_clock_retry_only_before_enable(self):
        bad = Mock(error="ValueError('CAN clock calibration requires a prompt, fresh register reply')")
        good = Mock(error=None)
        factory = Mock(side_effect=[bad, good])
        with patch.object(rig, "wait_ready", side_effect=[RuntimeError(bad.error), BASE]):
            driver, start = rig.open_with_feedback(factory, {})
        self.assertIs(driver, good)
        np.testing.assert_array_equal(start, BASE)
        bad.close.assert_called_once()
        bad.arm.assert_not_called()
        good.arm.assert_not_called()

    def plan(self):
        return rig.Approach(BASE, rig.target_pose(), LIMITS)

    def test_profile_and_settle(self):
        plan = self.plan()
        q = BASE.copy()
        for tick in range(1, 201):
            t = tick * rig.PERIOD
            new = np.array(plan.step(q, rig.PERIOD, t))
            self.assertLessEqual(max(abs(new - q)), rig.SPEED * rig.PERIOD + 1e-8)
            q = new
            if plan.settled:
                break
        self.assertTrue(plan.settled)
        self.assertLess(t, 5.)
        np.testing.assert_allclose(q[:6], rig.target_pose()[:6])
        self.assertEqual(q[6], BASE[6])

    def test_jaw_uses_startup_angle_and_is_excluded_from_settling(self):
        q = BASE.copy()
        q[6] = 71.432
        plan = rig.Approach(q, rig.target_pose(), LIMITS)
        for tick in range(1, 201):
            q[6] = 71 + (-1)**tick * 4
            command = np.array(plan.step(q, rig.PERIOD, tick * rig.PERIOD))
            self.assertEqual(command[6], 71.432)
            self.assertEqual(plan.velocity[6], 0)
            q = command
        self.assertTrue(plan.settled)

    def test_settling_accepts_up_to_one_degree_of_joint_motion(self):
        for span, expected in [(0.9, True), (1.1, False)]:
            plan = self.plan()
            plan.elapsed = plan.duration
            plan.reference = plan.target.copy()
            for tick in range(50):
                q = plan.target.copy()
                q[0] += (-1)**tick * span / 2
                plan.step(q, rig.PERIOD, tick * rig.PERIOD)
            self.assertEqual(plan.settled, expected)

    def test_duplicate_feedback_cannot_advance(self):
        plan = self.plan()
        reference = plan.step(BASE, .025, 2)
        self.assertEqual(plan.step(reference, .025, 2), reference)
        np.testing.assert_array_equal(plan.velocity, np.zeros(7))
        with self.assertRaisesRegex(RuntimeError, "timestamp"):
            plan.step(reference, .025, 1)

    def test_j2_damping_on_a_moving_reference(self):
        # Approximate the low-gain J2 servo with its logged Kp=45 and Kd=10.
        # All other axes follow perfectly. This isolates the velocity mismatch.
        for feedforward in (False, True):
            plan = self.plan()
            q = BASE.copy()
            for tick in range(1, 201):
                try:
                    target = np.array(plan.step(q, rig.PERIOD, tick * rig.PERIOD))
                except RuntimeError as exc:
                    self.assertIn("J2", str(exc))
                    self.assertFalse(feedforward)
                    break
                self.assertLessEqual(max(abs(plan.velocity)), rig.SPEED + 1e-8)
                self.assertEqual(plan.velocity[6], 0.)
                j2_speed = (45 / 10) * (target[1] - q[1])
                if feedforward:
                    j2_speed += plan.velocity[1]
                target[1] = q[1] + rig.PERIOD * j2_speed
                q = target
                if plan.settled:
                    break
            self.assertEqual(plan.settled, feedforward)
            if plan.settled:
                np.testing.assert_array_equal(plan.velocity, np.zeros(7))

    def test_stationary_hold_requires_healthy_fresh_feedback(self):
        driver = Mock(commands_ready=True, error=None)
        with patch.object(rig.time, "monotonic", lambda: 2), patch.object(rig, "ready_health") as health:
            for sample in [(BASE, False, 2), (BASE, True, 1)]:
                driver.read_sample.return_value = sample
                rig.cancel_velocity(driver, self.plan())
            driver.send.assert_not_called()
            driver.read_sample.return_value = (BASE, True, 1.99)
            health.side_effect = RuntimeError("motor fault")
            with self.assertRaisesRegex(RuntimeError, "motor fault"):
                rig.cancel_velocity(driver, self.plan())
            driver.send.assert_not_called()
            health.side_effect = None
            rig.cancel_velocity(driver, self.plan())
            driver.send.assert_called_once_with(BASE.tolist(), low_gain=True, velocity_deg_s=[0.] * 7)

    def test_five_degree_tolerance_applies_to_endpoint_hold_and_arrival(self):
        for offset, expected in [(2.09, True), (4.9, True), (5.0, True), (-5.0, True), (5.01, False)]:
            plan = self.plan()
            plan.elapsed = plan.duration
            plan.reference = plan.target.copy()
            measured = plan.target.copy()
            measured[0] += offset
            self.assertEqual(plan.at_start(measured), expected)
            if not expected:
                with self.assertRaisesRegex(RuntimeError, "J1 tracking error"):
                    plan.step(measured, rig.PERIOD, 0.)
                continue
            for tick in range(45):
                plan.step(measured, rig.PERIOD, tick * rig.PERIOD)
            self.assertEqual(plan.settled, expected)

    def test_tracking_and_deadline(self):
        plan = self.plan()
        with self.assertRaisesRegex(RuntimeError, "J4"):
            q = BASE.copy()
            q[3] += 4
            plan.step(q, rig.PERIOD, 1)
        with self.assertRaisesRegex(RuntimeError, "deadline"):
            plan.step(BASE, .2, 1)

    def test_reject_bad_start_or_target(self):
        for joint, value in [(0, 40), (1, -1), (6, -3)]:
            bad = BASE.copy()
            bad[joint] = value
            with self.assertRaises(ValueError):
                rig.Approach(bad, rig.target_pose(), LIMITS)
        for value in (np.nan, 220):
            bad = rig.target_pose()
            bad[1] = value
            with self.assertRaises(ValueError):
                rig.Approach(BASE, bad, LIMITS)

    def exercise_owner(self, fault=None):
        driver = Mock(enabled=False)
        driver.arm.side_effect = lambda q: setattr(driver, 'enabled', True)
        t = 100.
        q = BASE.copy()
        commands = []
        predicted = []
        def sleep(dt):
            nonlocal t
            t += dt
        def sample(*args):
            if fault == "J4" and t > 101:
                raise TimeoutError("J4 stale")
            return q, t, {}
        def send(command, **kwargs):
            nonlocal q
            commands.append((t, command, kwargs["velocity_deg_s"]))
            q = np.array(command)
        def predict(*args):
            predicted.append(t)
            return Mock(poll=lambda: 0, returncode=0)
        driver.send.side_effect = send
        def matched(*args):
            return None if fault == "deadline" else q
        with (patch.object(rig.time, "sleep", sleep), patch.object(rig.time, "monotonic", lambda: t),
              patch.object(rig, "samples", sample), patch.object(rig, "ready_health"),
              patch.object(rig, "matched", matched), patch.object(rig, "request_prediction", predict),
              patch.object(rig.sys, "stdin", io.StringIO("release\n")),
              patch.object(rig.select, "select", lambda *a: ([1] if predicted else [], [], [])),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()),
              tempfile.TemporaryDirectory() as tmp):
            if fault:
                with self.assertRaisesRegex(TimeoutError, fault):
                    rig.run_powered(driver, {}, self.plan(), "right", "", Path(tmp), threading.Event())
            else:
                rig.run_powered(driver, {}, self.plan(), "right", "", Path(tmp), threading.Event())
        driver.disarm.assert_called_once()
        self.assertEqual(len(predicted), int(fault is None))
        self.assertTrue(commands)
        self.assertTrue(any(0 < c[2][1] <= rig.SPEED for c in commands))
        self.assertLess(commands[-1][0], 105)
        if fault == "J4":
            self.assertLessEqual(commands[-1][0], 101)
        elif not fault:
            np.testing.assert_allclose(commands[-1][1][:6], rig.target_pose()[:6])
            self.assertTrue(all(c[1][6] == BASE[6] for c in commands))
            np.testing.assert_array_equal(commands[-1][2], np.zeros(7))

    def test_owner_predicts_once_and_releases(self):
        self.exercise_owner()

    def test_owner_feedback_failure(self):
        self.exercise_owner("J4")

    def test_owner_skips_inference_after_five_seconds(self):
        self.exercise_owner("deadline")


if __name__ == "__main__":
    unittest.main()
