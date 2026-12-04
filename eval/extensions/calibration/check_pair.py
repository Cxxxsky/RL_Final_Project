"""Validate training parity and policy identity before scoring the independent layouts."""
import json
import sys
from pathlib import Path

from env.interface_spec import FrozenMLPPolicy


def main(out):
    matched = ("seed", "use_history", "use_randomization", "num_envs",
               "total_env_steps", "updates", "unroll_length", "batch_size",
               "num_minibatches", "update_epochs", "learning_rate", "gamma",
               "gae_lambda", "clip_epsilon", "entropy_coef", "device",
               "bc_warm_start", "policy_params")
    for seed in (0, 1, 2):
        a = json.loads((out / f"A/seed-{seed}/seed_{seed}_summary.json").read_text())
        f = json.loads((out / f"F/seed_{seed}_summary.json").read_text())
        for field in matched:
            assert a[field] == f[field], (seed, field, a[field], f[field])
        assert f["total_env_steps"] == 20_029_440
        assert f["servo_response"]
        for arm in ("A", "F"):
            policy = FrozenMLPPolicy.from_npz(out / f"{arm}/seed_{seed}.npz")
            assert policy.group == f"group_{arm}" and policy.seed == seed and not policy.use_history
        print(f"Matched control and calibrated PPO training for seed {seed}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
