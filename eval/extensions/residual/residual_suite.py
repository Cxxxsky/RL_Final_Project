"""Evaluate plain and residual policies with the same held-out Stage 4 conditions."""
import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from env.interface_spec import DEFAULT_CONFIG_PATH, FrozenMLPPolicy, load_yaml_config
from env.nero_push_base_env import NeroPushBaseEnv
from eval.held_out import run_episode
from train.residual_actions import (CORRECTION_SCALE, GEOMETRY_GROUP, RESIDUAL_GROUP,
                                    compose_residual, geometric_action)


@dataclass
class GeometricPolicy:
    group = GEOMETRY_GROUP
    seed = "none"
    use_history = False

    def act(self, obs):
        return geometric_action(obs)


@dataclass
class ResidualPolicy:
    policy: FrozenMLPPolicy
    use_history: bool = True
    history_len: int = 5

    @property
    def group(self):
        return self.policy.group

    @property
    def seed(self):
        return self.policy.seed

    def act(self, obs):
        return compose_residual(obs, self.policy.act(obs))


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, default=94000)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    assert args.episodes > 0 and args.first_seed >= 0
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml_config()["evaluation"]
    policies, models = [GeometricPolicy()], {}
    for path in args.models:
        model = FrozenMLPPolicy.from_npz(path)
        key = f"{model.group}/seed_{model.seed}"
        if key in models:
            raise ValueError(f"Duplicate policy: {key}")
        models[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        if model.group == RESIDUAL_GROUP:
            if not model.use_history:
                raise ValueError(f"{key} must have a history input")
            model = ResidualPolicy(model, history_len=model.history_len)
        policies.append(model)
    env = NeroPushBaseEnv(backend="mujoco")
    trials, summary = [], []
    try:
        for model in policies:
            for condition, settings in cfg["held_out_conditions"].items():
                outcomes = []
                for layout in range(args.first_seed, args.first_seed + args.episodes):
                    result, _ = run_episode(env, model, settings, layout)
                    outcomes.append(dict(group=model.group, training_seed=model.seed,
                                         condition=condition, layout_seed=layout, **result))
                times = [r["first_hit_s"] for r in outcomes if r["success"]]
                summary.append(dict(group=model.group, training_seed=model.seed, condition=condition,
                                    episodes=len(outcomes), success_rate=len(times) / len(outcomes),
                                    mean_final_error_m=np.mean([r["error_m"] for r in outcomes]),
                                    mean_first_hit_s_success_only=np.mean(times) if times else None))
                trials.extend(outcomes)
            print(f"Evaluated {model.group} seed {model.seed}", flush=True)
    finally:
        env.close()
    write_rows(args.out / "episodes.csv", trials)
    write_rows(args.out / "summary.csv", summary)
    manifest = dict(protocol="stage3-queues-cube-noise-scaled-table", backend="mujoco",
                    first_seed=args.first_seed, episodes=args.episodes, models=models, settings=cfg,
                    residual_correction_scale=CORRECTION_SCALE,
                    config_sha256=hashlib.sha256(DEFAULT_CONFIG_PATH.read_bytes()).hexdigest())
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
