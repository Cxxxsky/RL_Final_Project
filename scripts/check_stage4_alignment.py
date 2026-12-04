"""Check scalar Stage 4 sensing and actuation against the team's Stage 3 wrapper."""
from types import SimpleNamespace

import numpy as np

from env.interface_spec import load_yaml_config
from eval.stage3_frames import Stage3Frames
from wrappers.core import VectorNeroWrapper


def main():
    config = load_yaml_config()
    for name, settings in config["evaluation"]["held_out_conditions"].items():
        for use_history in (False, True):
            seed = 83171
            wrapper = VectorNeroWrapper(1, condition=name, use_history=use_history)
            policy = SimpleNamespace(history_len=wrapper.history_len, use_history=use_history)
            frames = Stage3Frames(settings, seed, policy)
            commands = np.random.default_rng(4).uniform(-1, 1, (40, 2)).astype(np.float32)
            try:
                expected, _ = wrapper.reset(seed=seed)
                clean = wrapper.env._build_obs()[0]
                actual = frames.observe(clean, np.zeros(2, np.float32), first=True)
                np.testing.assert_array_equal(actual, expected[0])
                for sent in commands:
                    executed = frames.execute(sent)
                    expected, _, done, _ = wrapper.step(sent[None])
                    assert not done[0], "Unexpected reset during alignment check"
                    np.testing.assert_array_equal(executed, wrapper.last_executed_action[0])
                    actual = frames.observe(wrapper.env._build_obs()[0], sent)
                    np.testing.assert_array_equal(actual, expected[0])
            finally:
                wrapper.close()
            print(f"{name}, {actual.size} inputs: reset and 40 commands match")


if __name__ == "__main__":
    main()
