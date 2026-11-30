"""Check recording against HIMLoco's six-value environment step interface."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np


def recorder_class():
    path = Path(__file__).parents[1] / "scripts/himloco_rsl_rl/himloco_record_video.py"
    assert path.is_file(), "Play needs a recorder that preserves HIMLoco terminal observations"
    spec = importlib.util.spec_from_file_location("himloco_record_video", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.HimlocoRecordVideo


class SixValueEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}
    render_mode = "rgb_array"
    observation_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

    def __init__(self):
        self.steps = 0
        self.before_reset = {"critic": np.array([42.0])}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return {"policy": np.zeros(1)}, {}

    def step(self, action):
        self.steps += 1
        self.last_result = (
            {"policy": np.array([self.steps])},
            self.before_reset,
            np.array([1.0]),
            np.array([True]),
            np.array([False]),
            {"step": self.steps},
        )
        return self.last_result

    def render(self):
        return np.full((16, 16, 3), self.steps * 20, dtype=np.uint8)


class RecordingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp_path = Path(folder.name)

    def test_recording_preserves_terminal_observations_and_writes_video(self):
        tmp_path = self.tmp_path
        env = SixValueEnv()
        recorder = recorder_class()(
            env, video_folder=str(tmp_path), step_trigger=lambda step: step == 0,
            video_length=2, disable_logger=True,
        )
        recorder.reset()
        for _ in range(3):
            result = recorder.step(np.zeros(1))
            assert result is env.last_result
            assert result[1] is env.before_reset
        assert not recorder.recording
        recorder.close()
        files = list(tmp_path.glob("*.mp4"))
        assert len(files) == 1
        with imageio.get_reader(files[0]) as reader:
            assert reader.count_frames() == 3


    def test_close_saves_partial_recording_and_respects_start_trigger(self):
        tmp_path = self.tmp_path
        recorder = recorder_class()(
            SixValueEnv(), video_folder=str(tmp_path), step_trigger=lambda step: step == 1,
            video_length=10, disable_logger=True,
        )
        recorder.reset()
        recorder.step(np.zeros(1))
        assert not recorder.recording
        recorder.step(np.zeros(1))
        assert len(recorder.recorded_frames) == 1
        recorder.close()
        with imageio.get_reader(next(tmp_path.glob("*.mp4"))) as reader:
            assert reader.count_frames() == 1
