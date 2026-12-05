"""A failed integrity check must retry the same sealed archive before recording success."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "teleop"))
import button_upload
from quest_server import QuestServer
from replay_button import ButtonReplay


def test_retry_and_append(tmp_path, monkeypatch):
    calls = []
    archives = []
    verification = [False, True, True]

    def export(command, check):
        job = json.loads(Path(command[-2]).read_text())
        calls.append([e["sha256"] for e in job])
        meta = Path(command[-1]) / "meta"
        meta.mkdir(parents=True)
        (meta / "info.json").write_text(json.dumps({"total_episodes": len(job), "total_frames": 3 * len(job)}))
        raw = meta.parent / "corrections"
        raw.mkdir()
        lineage = [{"raw": Path(e["path"]).name, "sha256": e["sha256"], "layout": e["layout"]} for e in job]
        (raw / "manifest.json").write_text(json.dumps({"episodes": lineage}))

    class Client:
        def __enter__(self):
            self.asset = self
            return self

        def __exit__(self, *args):
            pass

        def push(self, path, **kwargs):
            archives.append(path)
            return SimpleNamespace(asset=SimpleNamespace(asset_id="test-asset"))

        def verify(self, asset, version):
            digest = hashlib.sha256(archives[-1].read_bytes()).hexdigest()
            return SimpleNamespace(passed=verification.pop(0), actual_sha256=digest)

    monkeypatch.setattr(button_upload.subprocess, "run", export)
    monkeypatch.setitem(sys.modules, "antioch", SimpleNamespace(Client=Client))
    record = {"episode": "1000", "frame": 8, "target": "left", "contact_model": "geometric"}
    (tmp_path / "button-1000-frame-8-old.json").write_text(json.dumps(record))
    layouts = {"1000": {"target": "left", "layout": {"travel_mm": 22.86}}}
    with pytest.raises(RuntimeError, match="verification failed"):
        button_upload.publish(tmp_path, layouts)
    assert not list(tmp_path.rglob("*.receipt.json"))
    first = button_upload.publish(tmp_path, layouts)
    assert first == button_upload.publish(tmp_path, layouts)
    assert archives[0] == archives[1] and len(calls) == 1
    # An old receipt can supply lineage even when its source recording is no longer open.
    receipt = next(tmp_path.rglob("*.receipt.json"))
    legacy = json.loads(receipt.read_text())
    del legacy["inputs"]
    receipt.write_text(json.dumps(legacy))
    (tmp_path / "button-1000-frame-7-skipped.json").write_text("skipped local file")
    chosen = tmp_path / "button-1000-frame-9-new.json"
    chosen.write_text(json.dumps({**record, "frame": 9, "layout": layouts["1000"]["layout"]}))
    second = button_upload.publish(tmp_path, {}, selected=chosen)
    assert second["episodes"] == 2 and first["version"] != second["version"]
    with zipfile.ZipFile(archives[-1]) as z:
        assert json.loads(z.read("meta/info.json"))["total_frames"] == 6
    assert second == button_upload.publish(tmp_path, {}, selected=chosen)
    assert len(archives) == 3


@pytest.mark.parametrize("local_only", [True, False])
def test_saved_buttons(tmp_path, monkeypatch, local_only):
    from concurrent.futures import Future
    from unittest.mock import Mock

    server = QuestServer()
    episodes = [{"id": str(i), "target": "left", "reason": "miss", "takeover": 0,
                 "layout": {"centres_m": {"left": [0.42, 0.03], "right": [0.42, -0.03]}, "head_top_m": 0.1,
                            "head_diameter_mm": 43, "housing_height_in": 2.5, "travel_mm": 22},
                 "frames": [[0, 0.0, [0] * 7, [0, 0], [0, 0, 0]]]} for i in range(2)]
    replay = ButtonReplay(server, SimpleNamespace(links=[], parts=[]), episodes, tmp_path, local_only=local_only)
    future = Future()
    submit = Mock(return_value=future)
    monkeypatch.setattr(replay.uploader, "submit", submit)

    def command(action, token):
        msg = {"type": "recovery", "command": action, "review": token}
        server._on_message(None, json.dumps(msg).encode())
        replay.commands(False)

    def save():
        replay.recorded = [{"t": 4.0, "joints_deg": [0] * 6, "jaw_m": 0, "button_travel_m": [0.022, 0]}]
        replay.finish()
        return replay.review

    first = save()
    skipped = replay.saved_file
    command("next", first)
    assert skipped.is_file() and replay.mode == "review" and replay.episode["id"] == "1"
    current = save()
    command("upload", first)
    submit.assert_not_called()
    command("upload", current)
    if local_only:
        submit.assert_not_called()
    else:
        command("upload", current)
        command("next", current)
        submit.assert_called_once_with(button_upload.publish, tmp_path, replay.episodes, selected=replay.saved_file)
        assert replay.upload_state == "uploading" and replay.mode == "saved"
        future.set_exception(RuntimeError("offline"))
        replay.commands(False)
        assert replay.upload_state == "failed" and "offline" in replay.note
        retry = Future()
        submit.return_value = retry
        command("upload", current)
        retry.set_result({"version": "v1-tested"})
        replay.commands(False)
        command("upload", current)
        assert replay.upload_state == "verified" and "v1-tested" in replay.note and submit.call_count == 2
    command("next", current)
    assert replay.mode == "complete"
    replay.resume_saved(skipped.name)
    assert replay.mode == "saved" and replay.episode["id"] == "0"
    replay.uploader.shutdown()
