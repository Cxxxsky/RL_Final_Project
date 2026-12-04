"""Paired held-out trials. Run with python -m eval.held_out from the repo root."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from env.interface_spec import DEFAULT_CONFIG_PATH, FrozenMLPPolicy, load_yaml_config
from env.nero_push_base_env import NeroPushBaseEnv
from eval.stage3_frames import Stage3Frames


def configure_dynamics(env, condition):
    scale = condition["friction_scale"]
    env.set_dynamics_scales(friction_scale=scale,
                            cube_mass_scale=condition.get("cube_mass_scale", 1.0))
    if env.backend == "mujoco":
        # For the equal-priority cube and plane, scaling only the cube leaves
        # the unscaled plane's friction in the generated contact.
        model = env._mj_model
        table_id = model.geom("table_plane").id
        model.geom_friction[table_id, 0] = env.spec.sliding_friction * scale


def run_episode(env, policy, condition, seed):
    configure_dynamics(env, condition)
    clean, info = env.reset(seed=seed)
    frames = Stage3Frames(condition, seed, policy)
    issued = np.zeros(2, np.float32)
    initial = info["cube_xy"].copy()
    path = [initial]
    for step in range(env.spec.max_episode_steps):
        observation = frames.observe(clean, issued, first=(step == 0))
        issued = policy.act(observation)
        if issued.shape != (2,) or not np.isfinite(issued).all():
            raise ValueError("Invalid action from frozen policy")
        clean, _, done, timeout, info = env.step(frames.execute(issued))
        path.append(info["cube_xy"].copy())
        if done or timeout:
            break
    first = info["first_success_step"]
    return dict(success=int(first is not None), error_m=info["final_position_error"],
                first_hit_s=None if first is None else first * env.spec.control_dt,
                start_x=float(initial[0]), start_y=float(initial[1]),
                target_x=float(info["target_xy"][0]), target_y=float(info["target_xy"][1])), path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--backend", choices=["numpy", "mujoco"], default="numpy")
    parser.add_argument("--first-seed", type=int, default=50000)
    args = parser.parse_args()
    cfg = load_yaml_config()["evaluation"]
    count = cfg["episodes_per_condition"] if args.episodes is None else args.episodes
    if count < 1 or args.first_seed < 0:
        parser.error("Invalid episode count or seed")
    args.out.mkdir(exist_ok=True, parents=True)
    trials, summaries, failures, models = [], [], {}, {}
    env = NeroPushBaseEnv(backend=args.backend)
    try:
        for model in args.models:
            policy = FrozenMLPPolicy.from_npz(model)
            key = f"{policy.group}/seed_{policy.seed}"
            if key in models:
                raise ValueError(f"Duplicate model: {key}")
            models[key] = hashlib.sha256(model.read_bytes()).hexdigest()
            for condition, settings in cfg["held_out_conditions"].items():
                rows = []
                for seed in range(args.first_seed, args.first_seed + count):
                    result, positions = run_episode(env, policy, settings, seed)
                    row = dict(group=policy.group, training_seed=policy.seed, condition=condition,
                               layout_seed=seed, **result)
                    rows.append(row)
                    if not row["success"]:
                        failure_key = f"{key}/{condition}"
                        if failure_key not in failures:
                            failures[failure_key] = dict(layout_seed=seed, target=[row["target_x"], row["target_y"]],
                                                         cube_xy=np.asarray(positions).tolist())
                trials.extend(rows)
                times = [r["first_hit_s"] for r in rows if r["success"]]
                summaries.append(dict(group=policy.group, training_seed=policy.seed, condition=condition,
                                      episodes=count, success_rate=len(times) / count,
                                      mean_final_error_m=np.mean([r["error_m"] for r in rows]),
                                      mean_first_hit_s_success_only=np.mean(times) if times else None))
    finally:
        env.close()
    # Write complete tables only. Record settings/hashes for reproducibility.
    for name, rows in (("episodes", trials), ("summary", summaries)):
        with (args.out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    manifest = dict(protocol="stage3-queues-cube-noise-scaled-table", backend=args.backend, first_seed=args.first_seed, episodes=count,
                    config_sha256=hashlib.sha256(DEFAULT_CONFIG_PATH.read_bytes()).hexdigest(),
                    settings=cfg, models=models)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (args.out / "example_failures.json").write_text(json.dumps(failures))
    print(f"Saved {len(trials)} episodes from {len(models)} models to {args.out}")


if __name__ == "__main__":
    main()
