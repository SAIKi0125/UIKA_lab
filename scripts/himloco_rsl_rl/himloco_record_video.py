"""Record video without changing HIMLoco's extended environment step result."""

from gymnasium.wrappers import RecordVideo


class HimlocoRecordVideo(RecordVideo):
    """Keep pre-reset observations in the six-value HIMLoco step interface.

    Gymnasium 1.2's recorder unpacks a standard five-value result. Recording
    only needs rendered frames, so preserve the complete result for the outer
    HimlocoVecEnvWrapper while retaining RecordVideo's trigger and save logic.
    """

    def step(self, action):
        result = self.env.step(action)
        self.step_id += 1

        if self.step_trigger and self.step_trigger(self.step_id):
            self.start_recording(f"{self.name_prefix}-step-{self.step_id}")
        if self.recording:
            self._capture_frame()
            if len(self.recorded_frames) > self.video_length:
                self.stop_recording()

        return result
