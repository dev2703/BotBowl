import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "teleop"))

from episode_recovery import EpisodeRecovery, read_failures


def make_archive(path, *, task="Stack", version=1):
    with h5py.File(path, "w") as file:
        file.attrs["format_version"] = version
        data = file.create_group("data")
        data.attrs["env_args"] = f'{{"env_name":"{task}","sim_args":{{"dt":0.1,"decimation":2}}}}'
        episode = data.create_group("demo_0")
        episode.attrs["success"] = False
        episode["actions"] = [[0] * 6 + [1], [0] * 6 + [-1], [0] * 6 + [-1]]
        poses = np.zeros((3, 7), dtype=np.float32)
        poses[:, 0] = [1, 2, 3]
        poses[:, 6 if version else 3] = 1
        episode["initial_state/rigid_object/cube/root_pose"] = poses[:1] * [0, 1, 1, 1, 1, 1, 1]
        episode["states/rigid_object/cube/root_pose"] = poses
        data.create_group("demo_1").attrs["success"] = False  # No recorded actions.
        data.create_group("demo_2").attrs["success"] = True


@pytest.mark.parametrize("version", [0, 1])
def test_archive_frames_align_with_actions_and_convert_legacy_quaternions(tmp_path, version):
    path = tmp_path / "old_failed.hdf5"
    make_archive(path, version=version)
    (episode,) = read_failures(path, "Stack", 0.05)
    assert episode.steps == 3
    assert episode.step_dt == pytest.approx(0.2)
    initial, closed = episode.frame(0)
    assert initial["rigid_object"]["cube"]["root_pose"].tolist() == [[0, 0, 0, 0, 0, 0, 1]]
    assert closed is False
    restored, closed = episode.frame(2)
    assert restored["rigid_object"]["cube"]["root_pose"].tolist() == [[2, 0, 0, 0, 0, 0, 1]]
    assert closed is True
    with pytest.raises(ValueError, match="different task"):
        read_failures(path, "DifferentTask", 0.05)


@pytest.fixture
def recorder():
    restored = []
    running = []
    gripper = []
    scene_state = {"rigid_object": {"cube": {"root_pose": torch.zeros((1, 7))}}, "articulation": {}}
    env = SimpleNamespace(
        cfg=SimpleNamespace(env_name="Stack"), step_dt=0.2,
        scene=SimpleNamespace(get_state=lambda **_: scene_state),
        recorder_manager=SimpleNamespace(reset=lambda: None),
        reset_to=lambda state, env_ids, is_relative: restored.append(state),
    )
    device = SimpleNamespace(running=False, set_running=running.append, prepare_takeover=gripper.append)
    return env, device, restored, running, gripper


@pytest.mark.parametrize("frame", [0, 2, 3])
def test_restart_rerecords_from_the_selected_frame_and_preserves_the_source(tmp_path, recorder, frame):
    source = tmp_path / "original_failed.hdf5"
    output = tmp_path / "new.hdf5"
    make_archive(source)
    before = source.read_bytes()
    env, device, restored, running, gripper = recorder
    recovery = EpisodeRecovery(env, device, output, source)
    (episode,) = recovery.episodes.values()
    with pytest.raises(ValueError, match="Finish the current attempt"):
        recovery.command({"command": "open", "episode": episode.id}, has_actions=True, reset=lambda: None)
    recovery.command({"command": "open", "episode": episode.id}, has_actions=False, reset=lambda: None)
    review = recovery.status()["review"]
    assert recovery.reviewing
    assert not recovery.command({"command": "seek", "review": review, "frame": frame}, has_actions=False, reset=lambda: None)
    with pytest.raises(ValueError, match="selected frame"):
        recovery.command({"command": "takeover", "review": review, "frame": (frame + 1) % 4}, has_actions=False, reset=lambda: None)
    request = {"command": "takeover", "review": review, "frame": frame}
    assert recovery.command(request, has_actions=False, reset=lambda: None)
    assert not recovery.command(request, has_actions=False, reset=lambda: None)
    assert not recovery.reviewing
    assert recovery.correcting
    assert restored[-1]["rigid_object"]["cube"]["root_pose"][0, 0] == frame
    assert restored[-1]["articulation"] == {}
    assert running[-1] is False and gripper == [frame != 0]
    recovery.finish_correction(output, "demo_0", success=True)
    assert f'"source_frame": {frame}' in output.with_suffix(".corrections.jsonl").read_text()
    assert source.read_bytes() == before


def test_detected_failure_opens_checkpoint_while_recorder_is_writing(tmp_path, recorder):
    env, device, restored, running, _ = recorder
    recovery = EpisodeRecovery(env, device, tmp_path / "stack.hdf5")
    make_archive(recovery.failed_path)
    with h5py.File(recovery.failed_path, "r+") as writer:
        writer.flush()
        recovery.detected_failure("demo_0", "Task termination")
        assert recovery.reviewing and running == [False]
        assert recovery.status()["episodes"][0]["reason"] == "Task termination"
        assert restored[-1]["rigid_object"]["cube"]["root_pose"][0, 0] == 0
        recovery.command({"command": "seek", "review": "old-review", "frame": 3}, has_actions=False, reset=lambda: None)
        assert recovery.status()["frame"] == 0
