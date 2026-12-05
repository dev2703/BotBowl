"""Exercise policy execution through the motor owner using a simulated rig."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

import button_approach as rig
from button_rollout import HZ, MAX_CHUNKS, ROWS, Rollout, write_json
from test_button_approach import BASE, LIMITS


class RolloutTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.plan = rig.Approach(BASE, rig.target_pose(), LIMITS)
        self.worker = Mock(poll=Mock(return_value=None))

    def owner(self, invalid=False, continuous=False):
        q = BASE.copy()
        now = 100.
        observations = []
        commands = []
        driver = Mock(enabled=False)
        driver.arm.side_effect = lambda _: setattr(driver, "enabled", True)
        driver.read_sample.side_effect = lambda: (q, True, now)
        driver.error = None

        def send(target, *, low_gain, velocity_deg_s):
            nonlocal q
            q = np.array(target)
            self.assertTrue(low_gain)
            self.assertEqual(q[6], BASE[6])
            self.assertEqual(velocity_deg_s[6], 0.)
            self.assertLessEqual(max(abs(np.array(velocity_deg_s))), rig.SPEED + 1e-8)
            if commands:
                self.assertLessEqual(max(abs(q - commands[-1])), rig.SPEED * rig.PERIOD + 1e-8)
            commands.append(q.copy())

        def sample(*_):
            # Measured jaw can drift. The physical jaw reference must stay pinned.
            measured = q.copy()
            measured[6] += .7
            frames = {k: (int(now * 1e9), 0, b"jpeg") for k in ("side", "wrist")}
            return measured, now, frames

        def sleep(dt):
            nonlocal now
            now += dt
            self.assertLess(now, 115)
            seq = len(observations)
            path = self.directory / f"obs-{seq}.json"
            if path.exists():
                obs = np.array(json.loads(path.read_text()))
                observations.append(obs)
                np.testing.assert_allclose(obs, sample()[0])
                rows = np.tile(obs, (ROWS, 1))
                rows[:, 0] += np.arange(1, ROWS + 1) * .2
                rows[:, 6] = 1000
                if invalid:
                    rows = rows[:, :5]
                write_json(self.directory / f"actions-{seq}.json", rows.tolist())

        driver.send.side_effect = send
        done = self.directory / "close"
        with (patch.object(rig.time, "monotonic", lambda: now), patch.object(rig.time, "sleep", sleep),
              patch.object(rig, "samples", sample), patch.object(rig, "matched", lambda *_: sample()[0]),
              patch.object(rig, "ready_health"), patch.object(rig.sys, "stdin", io.StringIO("release\n")),
              patch.object(rig.select, "select", lambda *_: ([1] if done.exists() or (continuous and len(observations) == 9) else [], [], [])),
              redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            args = (driver, {}, self.plan, "right", "", self.directory, threading.Event())
            if invalid:
                with self.assertRaisesRegex(ValueError, "10 by 7"):
                    rig.run_powered(*args, worker=self.worker, continuous=continuous)
            else:
                rig.run_powered(*args, worker=self.worker, continuous=continuous)
        driver.disarm.assert_called_once()
        return observations, commands

    def test_six_chunks_drive_arm_and_reobserve_after_each_chunk(self):
        obs, commands = self.owner()
        self.assertEqual(len(obs), MAX_CHUNKS)
        start = self.plan.target[0]
        np.testing.assert_allclose(np.array(obs)[:, 0], start + 2 * np.arange(MAX_CHUNKS))
        self.assertAlmostEqual(commands[-1][0], start + 2 * MAX_CHUNKS)

    def test_continuous_runs_past_six_chunks_until_release(self):
        obs, commands = self.owner(continuous=True)
        self.assertEqual(len(obs), 9)
        np.testing.assert_allclose(np.array(obs)[:, 0], self.plan.target[0] + 2 * np.arange(9))
        self.assertGreaterEqual(commands[-1][0], obs[-1][0])

    def test_fault_rejects_entire_chunk_then_releases(self):
        obs, commands = self.owner(invalid=True)
        self.assertEqual(len(obs), 1)
        np.testing.assert_allclose(commands[-1], self.plan.target)

    def test_late_replies_discarded_without_motion(self):
        q = self.plan.reference = self.plan.target.copy()
        rollout = Rollout(self.plan, self.directory, self.worker, 0., rig.SPEED,
                          rig.PERIOD, rig.MAX_GAP, rig.TRACKING_LIMIT)
        def tick(i):
            now = i * rig.PERIOD
            frames = {v: (int(now * 1e9), 0, b"jpeg") for v in ("side", "wrist")}
            np.testing.assert_array_equal(rollout.step(q, now, frames, now, lambda _: q), q)
        for i in range(1, 51):
            tick(i)
        rows = np.tile(q, (ROWS, 1))
        rows[:, 0] += 2
        write_json(self.directory / "actions-0.json", rows.tolist())
        tick(51)
        for i in range(52, 102):
            tick(i)
        write_json(self.directory / "actions-1.json", rows.tolist())
        with self.assertRaisesRegex(RuntimeError, "freshness"):
            tick(102)
        self.assertEqual(rollout.completed, 0)

    def test_clips_each_axis_and_holds_only_the_missing_value(self):
        q = self.plan.reference = self.plan.target.copy()
        q[0] = self.plan.upper[0] - .25
        rollout = Rollout(self.plan, self.directory, self.worker, 0., rig.SPEED,
                          rig.PERIOD, rig.MAX_GAP, rig.TRACKING_LIMIT)
        frames = {v: (25000000, 0, b"jpeg") for v in ("side", "wrist")}
        rollout.step(q, .025, frames, .025, lambda _: q)
        rows = np.tile(q, (ROWS, 1))
        rows[:, 0] = 999
        rows[:, 1] = -999
        rows[:, 2] += .225
        rows[:, 6] = 300
        rows = rows.tolist()
        rows[1][2] = None
        write_json(self.directory / "actions-0.json", rows)
        rollout.step(q, .05, frames, .05, lambda _: q)
        path = np.array(rollout.path)
        np.testing.assert_allclose(path[1:, 0], self.plan.upper[0])
        np.testing.assert_allclose(path[1:, 1], q[1] - np.arange(1, ROWS + 1) * rig.SPEED / HZ)
        np.testing.assert_allclose(path[1:, 2], q[2] + .225)
        np.testing.assert_allclose(path[:, 6], BASE[6])
        stuck = q.copy()
        for i in range(1, 30):
            t = .05 + i * rig.PERIOD
            ref = rollout.step(stuck, t, frames, t, lambda _: stuck)
            self.assertLessEqual(max(abs(ref[:6] - stuck[:6])), rig.TRACKING_LIMIT + 1e-9)
        self.assertAlmostEqual(ref[1], stuck[1] - rig.TRACKING_LIMIT)
        self.assertEqual(rollout.completed, 1)
        self.worker.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "disconnected"):
            rollout.step(q, t + rig.PERIOD, frames, t + rig.PERIOD, lambda _: q)
