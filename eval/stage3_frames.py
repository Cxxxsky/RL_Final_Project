"""Stage 3 sensing/actuation for the scalar NumPy and MuJoCo evaluation envs."""
import numpy as np

from wrappers.core import ActionQueue, HistoryStack, ObservationBuffer


class Stage3Frames:
    def __init__(self, condition, seed, policy):
        self.condition = condition
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 3]))
        self.sensor = ObservationBuffer(1, condition["obs_delay_steps"])
        self.actuator = ActionQueue(1, condition["act_delay_steps"])
        self.history = HistoryStack(1, policy.history_len) if policy.use_history else None

    def observe(self, clean, previous_sent, *, first=False):
        frame = np.asarray(clean, np.float32).reshape(1, 8).copy()
        bias = np.asarray(self.condition["pos_bias_xy_m"], np.float32).reshape(1, 2).copy()
        sigma = np.float32(self.condition["pos_noise_std_m"])
        if sigma:
            bias += (self.rng.normal(size=(1, 2)) * sigma).astype(np.float32)
        frame[:, 2:4] += bias
        frame[:, 4:6] -= bias
        frame[:, 6:8] = previous_sent
        if first:
            self.sensor.reset(frame)
            self.actuator.reset()
            stacked = self.history.reset(frame) if self.history else frame
        else:
            delayed = self.sensor.push(frame, self.condition["obs_delay_steps"])
            delayed[:, 6:8] = previous_sent
            stacked = self.history.push(delayed) if self.history else delayed
        return stacked[0]

    def execute(self, sent):
        cmd = np.clip(np.asarray(sent, np.float32).reshape(1, 2), -1, 1)
        return self.actuator.push(cmd, self.condition["act_delay_steps"])[0]
