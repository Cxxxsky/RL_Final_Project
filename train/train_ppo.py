"""Stage 2 PPO training entry point (Baton #2 — Zhiqi Zhang, 260010129).

Trains the nominal Group A baseline with the frozen reward/interface from
Stage 1, capacity-matched actor networks, and exports framework-agnostic
`.npz` policies for Stages 3-5.

Cloud H100 default (20M env steps, 2048 parallel envs), exactly as in
`configs/default.yaml`:

    python -m train.train_ppo --device cuda

Local CPU smoke / reproducibility run (example):

    python -m train.train_ppo --device cpu --num-envs 256 --total-env-steps 1048576

Group B/C/D and the Stage 3 wrappers are intentionally out of scope here; this
script only trains `group_A` (no history, no randomization), so that the
remaining groups are trained under identical budget and reward by Baton #3.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from env.interface_spec import DEFAULT_CONFIG_PATH, OBS_DIM, load_env_spec, load_yaml_config
from train.heuristic import heuristic_actions
from train.networks import CriticNetwork, build_actor
from train.vector_env import VectorNeroPushEnv


def parse_args() -> argparse.Namespace:
    cfg = load_yaml_config(DEFAULT_CONFIG_PATH)
    train_cfg = cfg["training"]
    parser = argparse.ArgumentParser(description="Train Group A PPO baseline for Nero planar pushing.")
    parser.add_argument("--group", default="group_A", choices=["group_A"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(cfg["project"]["seed_list"]))
    parser.add_argument("--num-envs", type=int, default=int(train_cfg["num_envs"]))
    parser.add_argument("--total-env-steps", type=int, default=int(train_cfg["total_env_steps"]))
    parser.add_argument("--unroll-length", type=int, default=int(train_cfg["unroll_length"]))
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Minibatch size; 0 (default) = rollout_size // num_minibatches as in configs/default.yaml.",
    )
    parser.add_argument("--num-minibatches", type=int, default=int(train_cfg["num_minibatches"]))
    parser.add_argument("--update-epochs", type=int, default=int(train_cfg["update_epochs"]))
    parser.add_argument("--learning-rate", type=float, default=float(train_cfg["learning_rate"]))
    parser.add_argument("--gamma", type=float, default=float(train_cfg["discount_gamma"]))
    parser.add_argument("--gae-lambda", type=float, default=float(train_cfg["gae_lambda"]))
    parser.add_argument("--clip-epsilon", type=float, default=float(train_cfg["clip_epsilon"]))
    parser.add_argument("--entropy-coef", type=float, default=float(train_cfg["entropy_coef"]))
    parser.add_argument(
        "--init-log-std",
        type=float,
        default=float(cfg["network"].get("init_log_std", -1.2)),
        help="Initial Gaussian log std of the actor.",
    )
    parser.add_argument(
        "--pretrain-heuristic-steps",
        type=int,
        default=0,
        help="Optional BC warm start: collect this many env steps from the Stage 1 pushing heuristic.",
    )
    parser.add_argument("--pretrain-epochs", type=int, default=3)
    parser.add_argument("--pretrain-lr", type=float, default=None)
    parser.add_argument(
        "--normalize-rewards",
        action="store_true",
        help="Divide step rewards by their rollout std before GAE (often needed for sparse manipulation rewards).",
    )
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "checkpoints" / "group_A"))
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-envs", type=int, default=256)
    parser.add_argument("--log-every", type=int, default=10, help="Log to stdout every N PPO updates.")
    parser.add_argument("--save-interval", type=int, default=100, help="Write a mid-training npz every N updates (0=off).")
    # Optional reward-weight overrides. Baton #2 is allowed to freeze the shared
    # coefficients once; the final values must be written back to configs/default.yaml
    # so that Groups B/C/D in Baton #3 use exactly the same reward.
    parser.add_argument("--reach-weight", type=float, default=None)
    parser.add_argument("--push-weight", type=float, default=None)
    parser.add_argument("--progress-weight", type=float, default=None)
    parser.add_argument("--action-reg-weight", type=float, default=None)
    parser.add_argument("--success-bonus", type=float, default=None)
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_values: torch.Tensor,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GAE(lambda) over a (T, N) rollout."""
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(rewards[0])
    next_values = last_values
    for t in reversed(range(rewards.shape[0])):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values * nonterminal - values[t]
        gae = delta + gamma * lam * nonterminal * gae
        advantages[t] = gae
        next_values = values[t]
    returns = advantages + values
    return advantages, returns


def evaluate_deterministic_policy(
    actor: Any,
    env: VectorNeroPushEnv,
    num_episodes: int,
    seed: int,
    device: torch.device,
) -> Dict[str, float]:
    """Closed-loop deterministic evaluation of the exported action mean."""
    obs, _ = env.reset(seed=seed)
    successes: List[bool] = []
    errors: List[float] = []
    completion_times: List[float] = []
    completed = 0
    actor.eval()
    while completed < num_episodes:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        with torch.no_grad():
            action = actor(obs_t).cpu().numpy()
        obs, _, done, info = env.step(action)
        idx = np.flatnonzero(done > 0)
        if idx.size:
            take = min(idx.size, num_episodes - completed)
            successes.extend(bool(v) for v in info.ever_success[idx[:take]])
            errors.extend(float(v) for v in info.final_position_error[idx[:take]])
            completion_times.extend(float(v) for v in info.completion_time_sec[idx[:take]])
            completed += take
    actor.train()
    return {
        "episodes": int(len(successes)),
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "mean_final_error_cm": float(np.mean(errors) * 100.0) if errors else 0.0,
        "median_final_error_cm": float(np.median(errors) * 100.0) if errors else 0.0,
        "mean_completion_time_sec": float(np.mean(completion_times)) if completion_times else 0.0,
    }


def pretrain_from_heuristic(
    actor: Any,
    env: VectorNeroPushEnv,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_steps: int,
    num_epochs: int,
    seed: int,
    lr: float | None = None,
) -> Dict[str, float]:
    """Optional behavior-cloning warm start from the frozen Stage 1 heuristic."""
    old_lrs = [group["lr"] for group in optimizer.param_groups]
    if lr is not None:
        for group in optimizer.param_groups:
            group["lr"] = lr
    obs, _ = env.reset(seed=seed + 50000)
    demo_obs: List[np.ndarray] = []
    demo_act: List[np.ndarray] = []
    for _ in range(max(1, num_steps // env.num_envs)):
        expert = heuristic_actions(obs)
        demo_obs.append(obs.copy())
        demo_act.append(expert)
        obs, _, _, _ = env.step(expert)

    demo_obs_t = torch.as_tensor(np.concatenate(demo_obs), dtype=torch.float32, device=device)
    demo_act_t = torch.as_tensor(np.concatenate(demo_act), dtype=torch.float32, device=device)
    losses: List[float] = []
    actor.train()
    for _ in range(max(1, num_epochs)):
        perm = torch.randperm(demo_obs_t.shape[0], device=device)
        for start in range(0, perm.numel(), 2048):
            idx = perm[start : start + 2048]
            loss = F.mse_loss(actor(demo_obs_t[idx]), demo_act_t[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            optimizer.step()
            losses.append(float(loss.detach()))
    for group, old_lr in zip(optimizer.param_groups, old_lrs):
        group["lr"] = old_lr
    return {"demo_transitions": int(demo_obs_t.shape[0]), "final_bc_loss": float(losses[-1])}


def train_one_seed(args: argparse.Namespace, seed: int, device: torch.device, spec: Any) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = load_yaml_config(DEFAULT_CONFIG_PATH)
    hidden_dims = tuple(cfg["network"]["current_mlp_hidden"])
    actor = build_actor(use_history=False, hidden_dims=hidden_dims, init_log_std=args.init_log_std).to(device)
    critic = CriticNetwork(OBS_DIM, hidden_dims=(256, 256)).to(device)
    optimizer = torch.optim.Adam(
        list(actor.parameters()) + list(critic.parameters()), lr=args.learning_rate
    )

    env = VectorNeroPushEnv(args.num_envs, spec=spec, seed=seed)
    obs, _ = env.reset()
    bc_info: Dict[str, float] = {}
    if args.pretrain_heuristic_steps > 0:
        bc_info = pretrain_from_heuristic(
            actor, env, optimizer, device, args.pretrain_heuristic_steps, args.pretrain_epochs, seed, args.pretrain_lr
        )
        obs, _ = env.reset()
        print(f"[seed {seed}] BC warm start: {bc_info}", flush=True)
    rollout_steps = args.unroll_length * args.num_envs
    minibatch_size = args.batch_size if args.batch_size > 0 else max(1, rollout_steps // args.num_minibatches)
    max_updates = max(1, math.ceil(args.total_env_steps / rollout_steps))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history: List[Dict[str, Any]] = []

    total_episodes = 0
    total_episode_successes = 0
    t_start = time.perf_counter()

    for update in range(1, max_updates + 1):
        obs_buf = torch.zeros((args.unroll_length, args.num_envs, 8), dtype=torch.float32, device=device)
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
        flat_obs = obs_buf.reshape(-1, 8)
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
                policy_losses.append(float(policy_loss.detach()))
                value_losses.append(float(value_loss.detach()))
                entropies.append(float(entropy.detach()))
                clip_fractions.append(float((torch.abs(ratio - 1.0) > args.clip_epsilon).float().mean()))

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
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "clip_fraction": float(np.mean(clip_fractions)),
            "log_std": float(actor.log_std.detach().mean().exp()),
            "elapsed_sec": time.perf_counter() - t_start,
        }
        history.append(record)

        if update % max(args.log_every, 1) == 0 or update == 1 or update == max_updates:
            print(
                f"[seed {seed}] update {update:5d}/{max_updates} | steps {steps_done:>10,d} | "
                f"reward {record['mean_step_reward']:7.3f} | SR {record['running_success_rate']*100:5.1f}% | "
                f"err {record['mean_final_error_cm']:5.2f} cm | pi_loss {record['policy_loss']:.3f} | "
                f"v_loss {record['value_loss']:.3f} | entropy {record['entropy']:.3f} | "
                f"elapsed {record['elapsed_sec']:.0f}s",
                flush=True,
            )

        if args.save_interval > 0 and update % args.save_interval == 0:
            actor.save_npz(
                out_dir / f"seed_{seed}_update_{update}.npz",
                group="group_A",
                seed=seed,
                use_history=False,
            )

    final_path = actor.save_npz(out_dir / f"seed_{seed}.npz", group="group_A", seed=seed, use_history=False)
    try:
        checkpoint_rel = str(final_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        checkpoint_rel = str(final_path).replace("\\", "/")
    eval_result = evaluate_deterministic_policy(actor, env, args.eval_episodes, seed + 10000, device)
    summary = {
        "group": "group_A",
        "seed": seed,
        "use_history": False,
        "use_randomization": False,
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
        "training_episodes": total_episodes,
        "final_running_success_rate": total_episode_successes / max(total_episodes, 1),
        "deterministic_eval": eval_result,
        "wall_clock_sec": time.perf_counter() - t_start,
    }
    (out_dir / f"seed_{seed}_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / f"seed_{seed}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def plot_curves(summaries: List[Dict[str, Any]], out_dir: Path) -> None:
    if not summaries:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for summary in summaries:
        seed = summary["seed"]
        history = json.loads((out_dir / f"seed_{seed}_history.json").read_text(encoding="utf-8"))
        steps = [h["env_steps"] for h in history]
        axes[0].plot(steps, [h["mean_step_reward"] for h in history], label=f"seed {seed}", alpha=0.85)
        axes[0].set_title("Group A: mean step reward")
        axes[0].set_xlabel("environment steps")
        axes[1].plot(steps, [h["running_success_rate"] for h in history], label=f"seed {seed}", alpha=0.85)
        axes[1].set_title("Group A: running success rate")
        axes[1].set_xlabel("environment steps")
        axes[2].plot(steps, [h["mean_final_error_cm"] for h in history], label=f"seed {seed}", alpha=0.85)
        axes[2].set_title("Group A: final position error")
        axes[2].set_xlabel("environment steps")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "group_A_training_curves.png", dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    spec = load_env_spec(DEFAULT_CONFIG_PATH)
    overrides = {
        name: value
        for name, value in (
            ("reach_weight", args.reach_weight),
            ("push_weight", args.push_weight),
            ("progress_weight", args.progress_weight),
            ("action_reg_weight", args.action_reg_weight),
            ("success_bonus", args.success_bonus),
        )
        if value is not None
    }
    if overrides:
        spec = replace(spec, **overrides)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print(f"Stage 2 PPO | group_A | device={device} | seeds={args.seeds}")
    print(f"num_envs={args.num_envs} | budget={args.total_env_steps:,} steps | unroll={args.unroll_length}")
    print(
        f"reward: reach={spec.reach_weight}, push={spec.push_weight}, progress={spec.progress_weight}, "
        f"action_reg={spec.action_reg_weight}, success_bonus={spec.success_bonus} (Baton #2 finalized, shared by A/B/C/D)"
    )
    print("=" * 78, flush=True)

    summaries = [train_one_seed(args, seed, device, spec) for seed in args.seeds]
    plot_curves(summaries, out_dir)
    (out_dir / "group_A_summary.json").write_text(
        json.dumps(
            {
                "group": "group_A",
                "trained_seeds": args.seeds,
                "network": "CurrentMLP 8-256-256-2 (tanh)",
                "device": str(device),
                "runs": summaries,
                "deterministic_eval_mean_success": float(
                    np.mean([s["deterministic_eval"]["success_rate"] for s in summaries])
                ),
                "deterministic_eval_mean_final_error_cm": float(
                    np.mean([s["deterministic_eval"]["mean_final_error_cm"] for s in summaries])
                ),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("\n" + "=" * 78)
    for s in summaries:
        ev = s["deterministic_eval"]
        print(
            f"seed {s['seed']}: steps={s['total_env_steps']:,}, policy_params={s['policy_params']:,}, "
            f"deterministic SR={ev['success_rate']*100:.1f}% ({ev['episodes']} eps), "
            f"mean_err={ev['mean_final_error_cm']:.2f} cm, ckpt={s['checkpoint']}"
        )
    print(f"Curves: {out_dir / 'group_A_training_curves.png'}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
