"""Review Isaac Lab episode checkpoints and start a new recording from one."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from uuid import uuid4

import h5py
import numpy as np
import torch


@dataclass(frozen=True)
class FailedEpisode:
    path: Path
    name: str
    steps: int
    step_dt: float
    legacy_quat: bool
    reason: str = "Recorded failure"

    @property
    def id(self) -> str:
        return f"{self.path.name}/{self.name}"

    def frame(self, frame: int) -> tuple[dict, bool]:
        if type(frame) is not int or not 0 <= frame <= self.steps:
            raise ValueError("Choose a frame on the episode timeline.")
        with h5py.File(self.path, "r") as file:
            group = file["data"][self.name]
            # Frame zero is the initial state. Frame n follows action n-1.
            checkpoint = group["initial_state" if frame == 0 else "states"]
            index = max(0, frame - 1)
            state = self._state_tree(checkpoint, index)
            closed = bool(group["actions"][index, -1] < 0)
        return state, closed

    def _state_tree(self, group: h5py.Group, index: int) -> dict:
        state = {}
        for key, item in group.items():
            if isinstance(item, h5py.Group):
                state[key] = self._state_tree(item, index)
            else:
                value = item[index : index + 1]
                if self.legacy_quat and key == "root_pose" and value.shape[-1] == 7:
                    value = value[..., [0, 1, 2, 4, 5, 6, 3]]
                state[key] = value
        return state

    def status(self) -> dict:
        return {"id": self.id, "steps": self.steps, "step_dt": self.step_dt, "reason": self.reason}


def read_failures(path: Path, task: str, step_dt: float, *, name: str | None = None) -> list[FailedEpisode]:
    """Index an archive without loading its action, state or observation arrays."""
    with h5py.File(path, "r") as file:
        data = file["data"]
        env_args = json.loads(data.attrs.get("env_args", "{}"))
        if env_args.get("env_name") != task:
            raise ValueError(f"{path.name} was recorded for a different task ({env_args.get('env_name')}).")
        sim = env_args.get("sim_args", {})
        recorded_dt = sim.get("dt", 0) * sim.get("decimation", 1)
        if not math.isfinite(recorded_dt) or recorded_dt <= 0:
            recorded_dt = step_dt
        legacy_quat = int(file.attrs.get("format_version", 0)) == 0
        names = [name] if name is not None else sorted(data, key=lambda key: (len(key), key))
        episodes = []
        for key in names:
            group = data[key]
            actions = group.get("actions")
            if (
                not bool(group.attrs.get("success", False))
                and isinstance(actions, h5py.Dataset)
                and len(actions.shape) == 2
                and actions.shape[0] > 0
                and actions.shape[1] == 7
                and "initial_state" in group and "states" in group
            ):
                episodes.append(FailedEpisode(path, key, len(actions), recorded_dt, legacy_quat))
        return episodes


def _to_scene_tensors(recorded: dict, expected: dict) -> dict:
    """Validate against the active scene and restore the empty groups HDF5 omits."""
    if not isinstance(recorded, dict) or recorded.keys() - expected.keys():
        raise ValueError("The episode's scene entities differ from the current task.")
    state = {}
    for key, target in expected.items():
        value = recorded.get(key)
        if isinstance(target, dict):
            state[key] = _to_scene_tensors({} if value is None else value, target)
        else:
            if not isinstance(value, np.ndarray) or value.shape != target.shape or not np.isfinite(value).all():
                raise ValueError(f"The episode checkpoint has incompatible state for {key}.")
            state[key] = torch.as_tensor(value, dtype=target.dtype, device=target.device)
    return state


class EpisodeRecovery:
    """Run on the simulation thread so review and teleoperation cannot step concurrently."""

    def __init__(self, env, device, output: Path, source: Path | None = None):
        self.env = env
        self.device = device
        self.failed_path = output.with_name(f"{output.stem}_failed.hdf5")
        self.lineage_path = output.with_suffix(".corrections.jsonl")
        self.episodes: dict[str, FailedEpisode] = {}
        self.episode: FailedEpisode | None = None
        self.review: str | None = None
        self.frame = 0
        self.gripper_closed = False
        self.error: str | None = None
        self.saved = 0
        if source is not None:
            self.episodes = {episode.id: episode for episode in self._read(source)}

    @property
    def reviewing(self) -> bool:
        return self.review is not None

    @property
    def correcting(self) -> bool:
        return self.episode is not None and not self.reviewing

    def _read(self, source: Path, name: str | None = None) -> list[FailedEpisode]:
        return read_failures(source, self.env.cfg.env_name, self.env.step_dt, name=name)

    def detected_failure(self, name: str, reason: str) -> None:
        self.device.set_running(False)
        failures = self._read(self.failed_path, name)
        if not failures:
            raise ValueError("The failed attempt did not contain replayable checkpoints.")
        episode = replace(failures[0], reason=reason)
        self.episodes[episode.id] = episode
        self._open(episode)
        self.error = None

    def _open(self, episode: FailedEpisode) -> None:
        # Start at a useful point before the observed failure, with the entire episode available.
        frame = max(0, episode.steps - max(1, round(1 / episode.step_dt)))
        self._restore(episode, frame)
        self.episode = episode
        self.review = uuid4().hex

    def _restore(self, episode: FailedEpisode, frame: int) -> None:
        recorded, closed = episode.frame(frame)
        state = _to_scene_tensors(recorded, self.env.scene.get_state(is_relative=True))
        # Native reset_to calls record_pre_reset. Clear the preview's initial state first so it
        # cannot export an empty failed demo each time the operator moves the timeline.
        self.env.recorder_manager.reset()
        self.env.reset_to(state, env_ids=None, is_relative=True)
        self.frame = frame
        self.gripper_closed = closed

    def command(self, request: dict, *, has_actions: bool, reset: Callable[[], None]) -> bool:
        """Apply a review command and return whether the operator requested a restart."""
        command = request.get("command")
        if command == "open":
            if self.device.running or has_actions or self.correcting:
                raise ValueError("Finish the current attempt before opening a failure.")
            episode = self.episodes.get(request.get("episode"))
            if episode is None:
                raise ValueError("This failure is no longer available.")
            self._open(episode)
        elif self.reviewing and request.get("review") == self.review:
            if command == "seek":
                frame = request.get("frame")
                if type(frame) is not int or frame != self.frame:
                    self._restore(self.episode, frame)
            elif command == "takeover":
                if request.get("frame") != self.frame:
                    raise ValueError("Wait for the selected frame to load before restarting.")
                self.device.set_running(False)
                self.device.prepare_takeover(self.gripper_closed)
                self.review = None
                self.error = None
                return True
            elif command == "exit":
                reset()
                self.clear_selection()
        self.error = None
        return False

    def clear_selection(self) -> None:
        self.episode = None
        self.review = None

    def finish_correction(self, dataset: Path, name: str, *, success: bool) -> None:
        if not self.correcting:
            return
        entry = {
            "source_dataset": self.episode.path.name,
            "source_episode": self.episode.name,
            "source_frame": self.frame,
            "source_sim_seconds": self.frame * self.episode.step_dt,
            "dataset": dataset.name,
            "episode": name,
            "success": success,
        }
        with self.lineage_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")
        self.saved += int(success)
        self.clear_selection()

    def status(self) -> dict:
        return {
            "episodes": [episode.status() for episode in reversed(self.episodes.values())],
            "mode": "review" if self.reviewing else "correction" if self.correcting else "idle",
            "episode": self.episode.id if self.episode else None,
            "review": self.review,
            "frame": self.frame if self.episode else None,
            "gripper": "closed" if self.gripper_closed else "open",
            "saved": self.saved,
            "error": self.error,
        }
