"""Run with the inference launcher's uv environment. No cloud calls or hardware."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import button_approach
import button_rollout
import start_buttons
from dreamscale_buttons import (DEFAULT_DEPLOYMENT, BASELINE_REPO, BASELINE_REVISION, BASELINE_SLUG, ButtonPolicy,
                                MODEL_REPO, MODEL_REVISION, CONTACT_REPO, CONTACT_REVISION, CONTACT_SLUG, resolve_deployment)


class PolicyTest(unittest.TestCase):
    def test_execution_transports_missing_values_for_per_axis_hold(self):
        session = Mock()
        session.contract = SimpleNamespace(camera_keys=["side", "wrist"], state_dim=7, action_dim=7,
                                           action_hz=15, chunk_size=10)
        values = np.ones((10, 7))
        values[0, :3] = [np.nan, np.inf, -np.inf]
        session.predict.return_value.actions = values
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for view in ("wrist", "side"):
                Image.new("RGB", (4, 4)).save(folder / f"0-{view}.jpg")
            button_rollout.write_json(folder / "obs-0.json", [1.] * 7)
            write = button_rollout.write_json
            def save_reply(path, payload):
                write(path, payload)
                (folder / "close").touch()
            with (patch("dreamscale_buttons.connect") as connect,
                  patch("dreamscale_buttons.dreamscale.robot.observation"),
                  patch.object(button_rollout, "write_json", save_reply)):
                connect.return_value.__enter__.return_value = ButtonPolicy(session, 10.5)
                button_rollout.serve(folder, "right", "deployment", 10.5)
            rows = json.loads((folder / "actions-0.json").read_text())
            self.assertEqual(rows[0], [None, None, None, 1., 1., 1., 10.5])
            self.assertEqual(len(rows), 10)

    def exercise_pin(self, explicit):
        session = Mock()
        session.contract = SimpleNamespace(camera_keys=["wrist", "side"], state_dim=7, action_dim=7, action_hz=15)
        raw = np.arange(70, dtype=np.float32).reshape(10, 7)
        session.predict.return_value.actions = raw
        policy = ButtonPolicy(session, explicit)
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        for measured in (31.5, 32.25):
            state = [1.] * 6 + [measured]
            with patch("dreamscale_buttons.dreamscale.robot.observation") as observation:
                result = policy.predict(wrist_rgb=frame, side_rgb=frame, state_deg=state, button="right")
                self.assertEqual(observation.call_args.kwargs["state"], state)
            np.testing.assert_array_equal(result[:, :6], raw[:, :6])
            np.testing.assert_array_equal(result[:, 6], np.full(10, 31.5 if explicit is None else explicit))
            self.assertFalse(np.shares_memory(result, raw))

    def test_first_sample_latches_width(self):
        self.exercise_pin(None)

    def test_preflight_pin_survives_drift(self):
        self.exercise_pin(13.125)

    def test_owner_snapshot_reaches_worker_with_original_gripper_setpoint(self):
        angles = np.array([1., 67., 55., -18., -8., 2., 60.1])
        gripper_hold = 63.75
        jpeg = io.BytesIO()
        Image.new("RGB", (8, 6)).save(jpeg, format="JPEG")
        frames = {k: (0, 1, jpeg.getvalue()) for k in ("wrist", "side")}
        row = dict(id="ckpt_ready", full_slug="clove-robotics/button", status="ready",
                   source={"repo": MODEL_REPO, "resolved_revision": MODEL_REVISION})
        session = Mock()
        session.contract = SimpleNamespace(camera_keys=["wrist", "side"], state_dim=7, action_dim=7, action_hz=15)
        session.predict.return_value.actions = [[1, 2, 3, 4, 5, 6, -20], [6, 5, 4, 3, 2, 1, 99]]
        with tempfile.TemporaryDirectory() as tmp:
            with patch("button_approach.subprocess.Popen") as spawn:
                button_approach.request_prediction(sys.executable, "right", Path(tmp), frames,
                                                   angles, gripper_hold, row["id"])
            worker_command = spawn.call_args.args[0]
            self.assertEqual(Path(worker_command[1]), Path(start_buttons.__file__))
            output = io.StringIO()
            with (patch.object(sys, "argv", worker_command[1:]),
                  patch("dreamscale.checkpoints_cmd.run_list", return_value={"checkpoints": [row]}),
                  patch("dreamscale.connect") as connection,
                  patch("dreamscale.robot.observation") as observation, redirect_stdout(output)):
                connection.return_value.__enter__.return_value = session
                start_buttons.main()
            connection.assert_called_once_with("pi0.5", deployment="ckpt_ready", keep_warm=0)
            self.assertEqual(observation.call_args.kwargs["state"], angles.tolist())
            self.assertEqual(observation.call_args.kwargs["cameras"]["wrist"].shape, (6, 8, 3))
            payload = json.loads(output.getvalue())
            self.assertEqual(payload["gripper_hold_deg"], 64)
            self.assertEqual(payload["state_deg"][6], 60)
            self.assertEqual(payload["actions_deg"], [[1, 2, 3, 4, 5, 6, 64], [6, 5, 4, 3, 2, 1, 64]])

    def test_baseline_is_explicit_and_resolves_again_by_worker_id(self):
        row = dict(status="ready", id="ckpt_old", full_slug=BASELINE_SLUG,
                   source={"repo": BASELINE_REPO, "resolved_revision": BASELINE_REVISION})
        with patch("dreamscale.checkpoints_cmd.run_list", return_value={"checkpoints": [row]}):
            with self.assertRaisesRegex(RuntimeError, "No ready"):
                resolve_deployment()
            for selector in ("baseline", BASELINE_SLUG, row["id"]):
                self.assertEqual(resolve_deployment(selector), row)
            row["source"] = {"repo": MODEL_REPO, "resolved_revision": MODEL_REVISION}
            with self.assertRaisesRegex(RuntimeError, "No ready"):
                resolve_deployment("baseline")

    def test_contact_slug_and_worker_id_require_contact_weights(self):
        row = dict(status="ready", id="ckpt_contact", full_slug=CONTACT_SLUG,
                   source={"repo": CONTACT_REPO, "resolved_revision": CONTACT_REVISION})
        with patch("dreamscale.checkpoints_cmd.run_list", return_value={"checkpoints": [row]}):
            for selector in (CONTACT_SLUG, row["id"]):
                self.assertEqual(resolve_deployment(selector), row)
            row["source"] = {"repo": MODEL_REPO, "resolved_revision": MODEL_REVISION}
            with self.assertRaisesRegex(RuntimeError, "No ready"):
                resolve_deployment(CONTACT_SLUG)

    def test_selects_the_pinned_ready_checkpoint(self):
        base = dict(status="ready", full_slug=DEFAULT_DEPLOYMENT, id="ckpt_a",
                    source={"repo": MODEL_REPO, "resolved_revision": MODEL_REVISION})
        with patch("dreamscale.checkpoints_cmd.run_list") as listing:
            listing.return_value = {"checkpoints": [dict(base, full_slug="clove-robotics/b601-button-pi05-step-3000", id="ckpt_other"),
                                                    dict(base, status="building"),
                                                    dict(base, source={"repo":MODEL_REPO,"resolved_revision":"old"})]}
            with self.assertRaisesRegex(RuntimeError, "No ready"):
                resolve_deployment()
            listing.return_value["checkpoints"].append(base)
            self.assertEqual(resolve_deployment()["id"], "ckpt_a")
            self.assertEqual(resolve_deployment(DEFAULT_DEPLOYMENT)["id"], "ckpt_a")
            with self.assertRaisesRegex(RuntimeError, "No ready"):
                resolve_deployment("wrong")


if __name__ == "__main__":
    unittest.main()
