"""Stage 3 controlled PPO ablations, reusing the frozen Stage 2 update procedure.

Run all nine full-budget policies with:
    python -m wrappers.train_ablation --device cpu --skip-completed

The actor, optimizer, rollout collection, GAE and PPO update order match Stage 2.
Only the observation dimension and external environment wrappers vary by group.
No behavior cloning or reward overrides are offered for these controlled runs.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env.interface_spec import DEFAULT_CONFIG_PATH, OBS_DIM, FrozenMLPPolicy, load_env_spec, load_yaml_config
from train.networks import CriticNetwork, build_actor
from train.train_ppo import compute_gae, evaluate_deterministic_policy, resolve_device
from wrappers.core import VectorNeroWrapper


def parse_args() -> argparse.Namespace:
    cfg = load_yaml_config(DEFAULT_CONFIG_PATH)
    t = cfg["training"]
    parser = argparse.ArgumentParser(description="Train controlled Stage 3 Group B/C/D PPO ablations.")
    parser.add_argument("--groups", nargs="+", default=["group_B", "group_C", "group_D"],
                        choices=["group_B", "group_C", "group_D"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(cfg["project"]["seed_list"]))
    parser.add_argument("--num-envs", type=int, default=int(t["num_envs"]))
    parser.add_argument("--total-env-steps", type=int, default=int(t["total_env_steps"]))
    parser.add_argument("--unroll-length", type=int, default=int(t["unroll_length"]))
    parser.add_argument("--batch-size", type=int, default=0,
                        help="0 reproduces Stage 2: rollout_size // num_minibatches (1280 by default).")
    parser.add_argument("--num-minibatches", type=int, default=int(t["num_minibatches"]))
    parser.add_argument("--update-epochs", type=int, default=int(t["update_epochs"]))
    parser.add_argument("--learning-rate", type=float, default=float(t["learning_rate"]))
    parser.add_argument("--gamma", type=float, default=float(t["discount_gamma"]))
    parser.add_argument("--gae-lambda", type=float, default=float(t["gae_lambda"]))
    parser.add_argument("--clip-epsilon", type=float, default=float(t["clip_epsilon"]))
    parser.add_argument("--entropy-coef", type=float, default=float(t["entropy_coef"]))
    parser.add_argument("--init-log-std", type=float, default=float(cfg["network"]["init_log_std"]))
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--out-root", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--skip-completed", action="store_true",
                        help="Reuse only checkpoints whose metadata, budget, config and curves match this run.")
    args = parser.parse_args()
    positive = ("num_envs", "total_env_steps", "unroll_length", "num_minibatches", "update_epochs",
                "eval_episodes", "torch_threads")
    for name in positive:
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.batch_size < 0 or args.save_interval < 0:
        parser.error("--batch-size and --save-interval must be nonnegative")
    if len(set(args.groups)) != len(args.groups) or len(set(args.seeds)) != len(args.seeds):
        parser.error("groups and seeds must not contain duplicates")
    # Kept explicitly false to preserve the frozen Stage 2 GAE inputs.
    args.normalize_rewards = False
    return args


def config_hash() -> str:
    return hashlib.sha256(DEFAULT_CONFIG_PATH.read_bytes()).hexdigest()


def source_provenance() -> Dict[str, Dict[str, str]]:
    """Record exact sources and a code digest insensitive to comments/docstrings."""
    files = ("wrappers/core.py", "wrappers/train_ablation.py", "train/vector_env.py",
             "train/networks.py", "train/train_ppo.py", "env/interface_spec.py",
             "env/nero_push_base_env.py")
    result = {}
    for relative in files:
        raw = (PROJECT_ROOT / relative).read_bytes()
        tree = ast.parse(raw.decode("utf-8-sig"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if (node.body and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)):
                    node.body = node.body[1:]
        code = ast.dump(tree, include_attributes=False).encode("utf-8")
        result[relative] = {"sha256": hashlib.sha256(raw).hexdigest(),
                            "algorithm_sha256": hashlib.sha256(code).hexdigest()}
    return result


def training_config(args: argparse.Namespace, cfg: Dict[str, Any], spec: Any, group: str) -> Dict[str, Any]:
    rollout = args.num_envs * args.unroll_length
    use_history = bool(cfg["ablation_groups"][group]["use_history"])
    return {
        "requested_env_steps": args.total_env_steps,
        "executed_env_steps": math.ceil(args.total_env_steps / rollout) * rollout,
        "updates": math.ceil(args.total_env_steps / rollout),
        "num_envs": args.num_envs, "unroll_length": args.unroll_length,
        "batch_size": args.batch_size if args.batch_size > 0 else max(1, rollout // args.num_minibatches),
        "num_minibatches": args.num_minibatches, "update_epochs": args.update_epochs,
        "learning_rate": args.learning_rate, "gamma": args.gamma, "gae_lambda": args.gae_lambda,
        "clip_epsilon": args.clip_epsilon, "entropy_coef": args.entropy_coef,
        "init_log_std": args.init_log_std, "value_coef": args.value_coef,
        "max_grad_norm": args.max_grad_norm, "normalize_rewards": False, "bc_warm_start": {},
        "actor_hidden_dims": cfg["network"]["history_mlp_hidden" if use_history else "current_mlp_hidden"],
        "critic_hidden_dims": [256, 256], "history_len": cfg["network"]["history_len"],
        "use_history": use_history,
        "use_randomization": bool(cfg["ablation_groups"][group]["use_randomization"]),
        "reward_weights": {name: getattr(spec, name) for name in
                           ("reach_weight", "push_weight", "progress_weight", "action_reg_weight", "success_bonus")},
        "eval_episodes": args.eval_episodes,
    }


def run_fingerprint(args: argparse.Namespace, group: str, seed: int, cfg: Dict[str, Any], spec: Any) -> str:
    sources = getattr(args, "training_source_provenance", None) or source_provenance()
    content = {"group": group, "seed": seed, "config_sha256": config_hash(),
               "training_config": training_config(args, cfg, spec, group),
               "resolved_env_spec": asdict(spec),
               "algorithm_sources": {p: v["algorithm_sha256"] for p, v in sources.items()}}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode("utf-8")).hexdigest()


def runtime_provenance(device: torch.device, args: argparse.Namespace) -> Dict[str, Any]:
    import yaml

    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "executable": sys.executable,
        "numpy": np.__version__, "torch": torch.__version__, "pyyaml": yaml.__version__,
        "platform": platform.platform(), "cpu": platform.processor(), "logical_cpu_count": os.cpu_count(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "cuda_runtime": torch.version.cuda,
        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "mixed_precision": False,
        "metric_collection": "Detached scalars reduced in float64 once per PPO update; parameters/RNG unchanged.",
    }


def validated_completed_run(args: argparse.Namespace, group: str, seed: int,
                            cfg: Dict[str, Any], spec: Any) -> Dict[str, Any] | None:
    """Treat files as completed only when their provenance and exported policy agree."""
    directory = Path(args.out_root) / group
    summary_path = directory / f"seed_{seed}_summary.json"
    if not summary_path.exists():
        return None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected = training_config(args, cfg, spec, group)
        assert summary["run_fingerprint"] == run_fingerprint(args, group, seed, cfg, spec)
        assert summary["group"] == group and summary["seed"] == seed
        assert summary["config_sha256"] == config_hash()
        assert summary["total_env_steps"] == expected["executed_env_steps"]
        assert summary["updates"] == expected["updates"]
        assert summary["training_config"] == expected
        assert summary["use_history"] == expected["use_history"]
        assert summary["use_randomization"] == expected["use_randomization"]
        assert summary["bc_warm_start"] == {}
        assert summary["deterministic_eval"]["episodes"] == args.eval_episodes
        assert summary["deterministic_training_distribution_eval"]["episodes"] == args.eval_episodes
        policy = FrozenMLPPolicy.from_npz(directory / f"seed_{seed}.npz")
        assert summary["checkpoint_sha256"] == hashlib.sha256((directory / f"seed_{seed}.npz").read_bytes()).hexdigest()
        assert policy.group == group and policy.seed == seed
        assert policy.use_history == expected["use_history"]
        assert policy.history_len == cfg["network"]["history_len"]
        assert policy.activation == "tanh"
        assert summary["policy_params"] == (69214 if policy.use_history else 68610)
        assert policy.weights[0].shape[0] == (40 if policy.use_history else 8)
        assert all(np.isfinite(a).all() for a in policy.weights + policy.biases)
        history = json.loads((directory / f"seed_{seed}_history.json").read_text(encoding="utf-8"))
        assert len(history) == expected["updates"]
        assert history[-1]["env_steps"] == expected["executed_env_steps"]
        assert all(np.isfinite(float(row[k])) for row in history for k in
                   ("mean_step_reward", "policy_loss", "value_loss", "entropy"))
        return summary
    except (AssertionError, KeyError, ValueError, TypeError, OSError) as exc:
        print(f"[{group} seed {seed}] existing run failed completion validation ({type(exc).__name__}); retraining.", flush=True)
        return None


def train_one_seed(args: argparse.Namespace, seed: int, device: torch.device, spec: Any, group: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    group_cfg = cfg["ablation_groups"][group]
    use_history = bool(group_cfg["use_history"])
    use_randomization = bool(group_cfg["use_randomization"])
    obs_dim = OBS_DIM * (int(cfg["network"]["history_len"]) if use_history else 1)
    hidden_dims = tuple(cfg["network"]["history_mlp_hidden" if use_history else "current_mlp_hidden"])
    actor = build_actor(use_history=use_history, hidden_dims=hidden_dims, init_log_std=args.init_log_std).to(device)
    critic = CriticNetwork(obs_dim, hidden_dims=(256, 256)).to(device)
    optimizer = torch.optim.Adam(
        list(actor.parameters()) + list(critic.parameters()), lr=args.learning_rate
    )

    env = VectorNeroWrapper(
        args.num_envs, spec=spec, seed=seed, use_history=use_history,
        use_randomization=use_randomization, config=cfg,
    )
    obs, _ = env.reset()
    bc_info: Dict[str, float] = {}  # Frozen Group A used no BC; neither do B/C/D.
    rollout_steps = args.unroll_length * args.num_envs
    minibatch_size = args.batch_size if args.batch_size > 0 else max(1, rollout_steps // args.num_minibatches)
    max_updates = max(1, math.ceil(args.total_env_steps / rollout_steps))

    out_dir = Path(args.out_root) / group
    out_dir.mkdir(parents=True, exist_ok=True)
    history: List[Dict[str, Any]] = []

    total_episodes = 0
    total_episode_successes = 0
    t_start = time.perf_counter()

    for update in range(1, max_updates + 1):
        obs_buf = torch.zeros((args.unroll_length, args.num_envs, obs_dim), dtype=torch.float32, device=device)
        raw_buf = torch.zeros((args.unroll_length, args.num_envs, 2), dtype=torch.float32, device=device)
        logp_buf = torch.zeros((args.unroll_length, args.num_envs), dtype=torch.float32, device=device)
        value_buf = torch.zeros((args.unroll_length, args.num_envs), dtype=torch.float32, device=device)
        reward_buf = torch.zeros((args.unroll_length, args.num_envs), dtype=torch.float32, device=device)
        done_buf = torch.zeros((args.unroll_length, args.num_envs), dtype=torch.float32, device=device)

        rollout_reward_sum = 0.0
        rollout_done_successes = 0
        rollout_dones = 0
        rollout_final_errors: List[float] = []

        for t in range(args.unroll_length):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                action, log_prob, _, raw_action = actor.sample(obs_t)
                value = critic(obs_t)
            cpu_action = action.cpu().numpy()
            next_obs, reward, done, info = env.step(cpu_action)

            obs_buf[t] = obs_t
            raw_buf[t] = raw_action
            logp_buf[t] = log_prob
            value_buf[t] = value
            reward_buf[t] = torch.as_tensor(reward, dtype=torch.float32, device=device)
            done_buf[t] = torch.as_tensor(done, dtype=torch.float32, device=device)

            rollout_reward_sum += float(np.mean(reward))
            finished = np.flatnonzero(done > 0)
            if finished.size:
                rollout_dones += finished.size
                rollout_done_successes += int(np.count_nonzero(info.ever_success[finished]))
                rollout_final_errors.extend(float(v) for v in info.final_position_error[finished])
            obs = next_obs

        with torch.no_grad():
            last_values = critic(torch.as_tensor(obs, dtype=torch.float32, device=device))
        rewards_for_gae = reward_buf
        if args.normalize_rewards:
            reward_scale = max(float(reward_buf.std(unbiased=False)), 0.05)
            rewards_for_gae = reward_buf / reward_scale
        advantages, returns = compute_gae(
            rewards_for_gae, value_buf, done_buf, last_values, args.gamma, args.gae_lambda
        )
        flat_adv = advantages.reshape(-1)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std(unbiased=False) + 1e-8)
        flat_returns = returns.reshape(-1)
        flat_obs = obs_buf.reshape(-1, obs_dim)
        flat_raw = raw_buf.reshape(-1, 2)
        flat_logp = logp_buf.reshape(-1)
        flat_values = value_buf.reshape(-1)

        policy_losses, value_losses, entropies, clip_fractions = [], [], [], []
        for _ in range(args.update_epochs):
            perm = torch.randperm(flat_obs.shape[0], device=device)
            for start in range(0, flat_obs.shape[0], minibatch_size):
                idx = perm[start : start + minibatch_size]
                new_logp, entropy = actor.evaluate_actions(flat_obs[idx], flat_raw[idx])
                ratio = torch.exp(new_logp - flat_logp[idx])
                surr1 = ratio * flat_adv[idx]
                surr2 = torch.clamp(ratio, 1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon) * flat_adv[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_pred = critic(flat_obs[idx])
                value_loss = F.mse_loss(value_pred, flat_returns[idx])
                loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(actor.parameters()) + list(critic.parameters()), args.max_grad_norm
                )
                optimizer.step()
                # Defer device-to-host copies until the update ends. These detached
                # diagnostics do not participate in gradients or RNG consumption.
                policy_losses.append(policy_loss.detach())
                value_losses.append(value_loss.detach())
                entropies.append(entropy.detach())
                clip_fractions.append((torch.abs(ratio - 1.0) > args.clip_epsilon).float().mean().detach())

        metric_means = torch.stack([
            torch.stack(values).double().mean()
            for values in (policy_losses, value_losses, entropies, clip_fractions)
        ]).cpu().tolist()
        total_episodes += rollout_dones
        total_episode_successes += rollout_done_successes
        steps_done = update * rollout_steps
        record = {
            "update": update,
            "env_steps": steps_done,
            "mean_step_reward": rollout_reward_sum / args.unroll_length,
            "rollout_success_rate": rollout_done_successes / max(rollout_dones, 1),
            "rollout_episodes": rollout_dones,
            "running_success_rate": total_episode_successes / max(total_episodes, 1),
            "mean_final_error_cm": float(np.mean(rollout_final_errors) * 100.0) if rollout_final_errors else 0.0,
            "policy_loss": metric_means[0],
            "value_loss": metric_means[1],
            "entropy": metric_means[2],
            "clip_fraction": metric_means[3],
            "log_std": float(actor.log_std.detach().mean().exp()),
            "elapsed_sec": time.perf_counter() - t_start,
        }
        history.append(record)

        if update % max(args.log_every, 1) == 0 or update == 1 or update == max_updates:
            print(
                f"[{group} seed {seed}] update {update:5d}/{max_updates} | steps {steps_done:>10,d} | "
                f"reward {record['mean_step_reward']:7.3f} | SR {record['running_success_rate']*100:5.1f}% | "
                f"err {record['mean_final_error_cm']:5.2f} cm | pi_loss {record['policy_loss']:.3f} | "
                f"v_loss {record['value_loss']:.3f} | entropy {record['entropy']:.3f} | "
                f"elapsed {record['elapsed_sec']:.0f}s",
                flush=True,
            )

        if args.save_interval > 0 and update % args.save_interval == 0:
            actor.save_npz(
                out_dir / f"seed_{seed}_update_{update}.npz",
                group=group,
                seed=seed,
                use_history=use_history,
            )

    final_path = actor.save_npz(out_dir / f"seed_{seed}.npz", group=group, seed=seed, use_history=use_history)
    try:
        checkpoint_rel = str(final_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        checkpoint_rel = str(final_path).replace("\\", "/")
    # Independent evaluators keep nominal performance comparable to frozen Group A.
    nominal_env = VectorNeroWrapper(
        args.num_envs, spec=spec, seed=seed, use_history=use_history,
        use_randomization=False, config=cfg, condition="nominal",
    )
    eval_result = evaluate_deterministic_policy(actor, nominal_env, args.eval_episodes, seed + 10000, device)
    nominal_env.close()
    training_eval = evaluate_deterministic_policy(actor, env, args.eval_episodes, seed + 10000, device)
    env.close()
    summary = {
        "group": group,
        "seed": seed,
        "use_history": use_history,
        "use_randomization": use_randomization,
        "num_envs": args.num_envs,
        "total_env_steps": steps_done,
        "updates": max_updates,
        "unroll_length": args.unroll_length,
        "batch_size": minibatch_size,
        "num_minibatches": args.num_minibatches,
        "update_epochs": args.update_epochs,
        "learning_rate": args.learning_rate,
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
        "clip_epsilon": args.clip_epsilon,
        "entropy_coef": args.entropy_coef,
        "device": str(device),
        "bc_warm_start": bc_info,
        "policy_params": actor.param_count(),
        "checkpoint": checkpoint_rel,
        "checkpoint_sha256": hashlib.sha256(final_path.read_bytes()).hexdigest(),
        "training_episodes": total_episodes,
        "final_running_success_rate": total_episode_successes / max(total_episodes, 1),
        "deterministic_eval": eval_result,
        "deterministic_eval_condition": "nominal",
        "deterministic_training_distribution_eval": training_eval,
        "training_env_backend": "frozen_vector_numpy",
        "config_sha256": config_hash(),
        "run_fingerprint": run_fingerprint(args, group, seed, cfg, spec),
        "training_config": training_config(args, cfg, spec, group),
        "reward_weights": training_config(args, cfg, spec, group)["reward_weights"],
        "resolved_env_spec": asdict(spec),
        "randomization_config": cfg["randomization"] if use_randomization else {},
        "software_hardware": runtime_provenance(device, args),
        "source_provenance": args.training_source_provenance,
        "wall_clock_sec": time.perf_counter() - t_start,
    }
    (out_dir / f"seed_{seed}_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / f"seed_{seed}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def plot_curves(summaries: List[Dict[str, Any]], out_dir: Path, group: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for summary in summaries:
        seed = summary["seed"]
        history = json.loads((out_dir / f"seed_{seed}_history.json").read_text(encoding="utf-8"))
        steps = [h["env_steps"] for h in history]
        for ax, key in zip(axes, ("mean_step_reward", "running_success_rate", "mean_final_error_cm")):
            ax.plot(steps, [h[key] for h in history], label=f"seed {seed}", alpha=0.85)
    for ax, title in zip(axes, ("mean step reward", "running success rate", "final position error (cm)")):
        ax.set_title(f"{group}: {title}")
        ax.set_xlabel("environment steps")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / f"{group}_training_curves.png", dpi=160)
    plt.close(fig)


def write_group_summary(summaries: List[Dict[str, Any]], out_dir: Path, group: str,
                        cfg: Dict[str, Any], device: torch.device) -> None:
    use_history = bool(cfg["ablation_groups"][group]["use_history"])
    summary = {
        "group": group,
        "trained_seeds": [s["seed"] for s in summaries],
        "network": "HistoryMLP 40-242-242-2 (tanh)" if use_history else "CurrentMLP 8-256-256-2 (tanh)",
        "device": str(device), "runs": summaries,
        "config_sha256": config_hash(),
        "deterministic_eval_condition": "nominal",
        "deterministic_eval_mean_success": float(np.mean([s["deterministic_eval"]["success_rate"] for s in summaries])),
        "deterministic_eval_mean_final_error_cm": float(np.mean([s["deterministic_eval"]["mean_final_error_cm"] for s in summaries])),
        "training_distribution_mean_success": float(np.mean([
            s["deterministic_training_distribution_eval"]["success_rate"] for s in summaries])),
        "held_out_evaluation": "Reserved for Stage 4; these are nominal and training-distribution checks only.",
    }
    (out_dir / f"{group}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.training_source_provenance = source_provenance()
    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)
    # Keep PyTorch's baseline precision defaults; record them in each summary.
    device = resolve_device(args.device)
    cfg = load_yaml_config(DEFAULT_CONFIG_PATH)
    spec = load_env_spec(DEFAULT_CONFIG_PATH)
    print(f"Stage 3 PPO | groups={args.groups} | seeds={args.seeds} | device={device} | threads={args.torch_threads}", flush=True)
    print(f"No BC | unchanged shared reward | config_sha256={config_hash()}", flush=True)
    for group in args.groups:
        out_dir = Path(args.out_root) / group
        out_dir.mkdir(parents=True, exist_ok=True)
        summaries = []
        for seed in args.seeds:
            completed = validated_completed_run(args, group, seed, cfg, spec) if args.skip_completed else None
            if completed is not None:
                print(f"[{group} seed {seed}] validated complete checkpoint; skipping.", flush=True)
                summaries.append(completed)
            else:
                summaries.append(train_one_seed(args, seed, device, spec, group, cfg))
        plot_curves(summaries, out_dir, group)
        write_group_summary(summaries, out_dir, group, cfg, device)
        for run in summaries:
            ev = run["deterministic_eval"]
            print(f"{group} seed {run['seed']}: {run['total_env_steps']:,} steps | "
                  f"nominal SR={ev['success_rate']*100:.1f}% | "
                  f"training SR={run['deterministic_training_distribution_eval']['success_rate']*100:.1f}% | "
                  f"wall={run['wall_clock_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

