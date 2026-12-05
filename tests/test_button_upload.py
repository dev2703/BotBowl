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
    (tmp_path / "button-1000-frame-9-new.json").write_text(json.dumps({**record, "frame": 9, "layout": layouts["1000"]["layout"]}))
    second = button_upload.publish(tmp_path, layouts)
    assert second["episodes"] == 2 and first["version"] != second["version"]
    with zipfile.ZipFile(archives[-1]) as z:
        assert json.loads(z.read("meta/info.json"))["total_frames"] == 6
