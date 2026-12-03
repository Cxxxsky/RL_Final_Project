"""CPU handoff checks for Stage 3 wrappers and all nine B/C/D policies.

Run ``python scripts/verify_stage3.py`` for the complete handoff gate. During
implementation, ``--skip-checkpoints`` runs only behavioral checks and explicitly
does not certify a completed training handoff. No training or files are written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env.interface_spec import (  # noqa: E402
    FrozenMLPPolicy,
    compute_shared_reward,
    count_mlp_params,
    load_env_spec,
    load_yaml_config,
)
from train.vector_env import VectorNeroPushEnv  # noqa: E402
from wrappers import (  # noqa: E402
    ActionQueue,
    HistoryStack,
    ObservationBuffer,
    VectorNeroWrapper,
    make_ablation_env,
)

FROZEN_REWARD = {
    "reach_weight": 4.0,
    "push_weight": 3.0,
    "progress_weight": 20.0,
    "action_reg_weight": 0.01,
    "success_bonus": 10.0,
}
GROUP_FLAGS = {"group_B": (False, True), "group_C": (True, False), "group_D": (True, True)}
FROZEN_RANDOMIZATION = {
    "obs_delay_steps_range": [0, 3],
    "act_delay_steps_range": [0, 3],
    "pos_noise_std_m": 0.003,
    "friction_scale_range": [0.65, 1.35],
    "cube_mass_scale_range": [0.70, 1.30],
}


def close(actual: Any, expected: Any, message: str = "", atol: float = 1e-6) -> None:
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=atol, err_msg=message)


def condition(**overrides: Any) -> dict[str, Any]:
    result = {
        "obs_delay_steps": 0,
        "act_delay_steps": 0,
        "pos_noise_std_m": 0.0,
        "pos_bias_xy_m": [0.0, 0.0],
        "friction_scale": 1.0,
        "cube_mass_scale": 1.0,
    }
    result.update(overrides)
    return result


def frames(*labels: float) -> np.ndarray:
    """Distinct hand-written frame labels make time-order errors visible."""
    return np.repeat(np.asarray(labels, dtype=np.float32)[:, None], 8, axis=1)


def verify_queue_timing() -> None:
    sensor = ObservationBuffer(3, max_delay=4)
    actuator = ActionQueue(3, max_delay=4)
    sensor.reset(frames(10, 20, 30))
    actuator.reset()
    # Lanes have delays 0, 2 and 4. Sensor history is padded with the reset frame;
    # actuator history is padded with zero commands. These tables are the public
    # timing contract, rather than a second implementation of a ring buffer.
    sensor_expected = [
        [11, 20, 30], [12, 20, 30], [13, 21, 30],
        [14, 22, 30], [15, 23, 31], [16, 24, 32],
    ]
    actuator_expected = [
        [0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [0.3, 0.1, 0.0],
        [0.4, 0.2, 0.0], [0.5, 0.3, 0.1], [0.6, 0.4, 0.2],
    ]
    for step, (expected_obs, expected_action) in enumerate(zip(sensor_expected, actuator_expected), 1):
        got = sensor.push(frames(10 + step, 20 + step, 30 + step), np.array([0, 2, 4]))
        close(got, frames(*expected_obs), f"sensor latency at step {step}")
        action = np.full((3, 2), step / 10.0, dtype=np.float32)
        executed = actuator.push(action, np.array([0, 2, 4]))
        close(executed, np.repeat(np.array(expected_action)[:, None], 2, axis=1),
              f"actuator latency at step {step}")
    # Reset one lane while both other queues remain in flight.
    sensor.reset(frames(90), indices=np.array([1]))
    actuator.reset(indices=np.array([1]))
    close(sensor.push(frames(17, 91, 37), np.array([0, 2, 4])), frames(17, 90, 33))
    close(actuator.push(np.full((3, 2), 0.7, dtype=np.float32), np.array([0, 2, 4])),
          [[0.7, 0.7], [0.0, 0.0], [0.3, 0.3]])
    print("[PASS] Exact 0/2/4-step sensor and actuator timing; partial reset preserves other lanes.")


def verify_history_order() -> None:
    history = HistoryStack(2, history_len=5)
    history.reset(frames(1, 10))
    close(history.get()[0].reshape(5, 8), frames(1, 1, 1, 1, 1))
    history.push(frames(2, 20))
    got = history.push(frames(3, 30)).reshape(2, 5, 8)
    close(got[0], frames(1, 1, 1, 2, 3))
    close(got[1], frames(10, 10, 10, 20, 30))
    history.reset(frames(90), indices=np.array([0]))
    close(history.get()[0].reshape(5, 8), frames(90, 90, 90, 90, 90))
    close(history.get()[1].reshape(5, 8), frames(10, 10, 10, 20, 30))
    got = history.push(frames(91, 40)).reshape(2, 5, 8)
    close(got[0], frames(90, 90, 90, 90, 91))
    close(got[1], frames(10, 10, 20, 30, 40))
    print("[PASS] K=5 history is oldest-to-newest, reset-padded, and isolated across lanes.")


def verify_nominal_equivalence() -> None:
    # A short horizon deliberately crosses autoreset boundaries more than once.
    spec = replace(load_env_spec(), max_episode_steps=7)
    nominal = VectorNeroPushEnv(8, spec=spec, seed=3)
    wrapped = VectorNeroWrapper(8, spec=spec, seed=3, condition=condition())
    try:
        obs_n, _ = nominal.reset(seed=123)
        obs_w, _ = wrapped.reset(seed=123)
        close(obs_w, obs_n, "zero-perturbation reset")
        rng = np.random.default_rng(42)
        for _ in range(25):
            action = rng.uniform(-0.5, 0.5, (8, 2)).astype(np.float32)
            obs_n, reward_n, done_n, info_n = nominal.step(action)
            obs_w, reward_w, done_w, info_w = wrapped.step(action)
            close(obs_w, obs_n, "zero-perturbation observation")
            close(reward_w, reward_n, "zero-perturbation reward")
            close(done_w, done_n)
            for field in fields(info_n):
                close(getattr(info_w, field.name), getattr(info_n, field.name), field.name)
    finally:
        nominal.close()
        wrapped.close()
    print("[PASS] Zero-perturbation wrapper exactly preserves nominal trajectories and terminal metrics.")


def verify_sent_action_and_physical_delay() -> None:
    env = VectorNeroWrapper(1, seed=11, condition=condition(obs_delay_steps=3, act_delay_steps=2))
    try:
        obs0, _ = env.reset(seed=11)
        ee0 = env.base_env.ee_xy.copy()
        commands = [np.array([[0.25, 0.10]], dtype=np.float32),
                    np.array([[-0.15, 0.20]], dtype=np.float32),
                    np.array([[0.10, -0.20]], dtype=np.float32)]
        previous_sent = np.zeros(2, dtype=np.float32)
        for index, command in enumerate(commands):
            previous_distance = float(np.linalg.norm(env.base_env.target_xy[0] - env.base_env.cube_xy[0]))
            obs, reward, _, _ = env.step(command)
            expected_reward, _ = compute_shared_reward(
                env.base_env.ee_xy[0], env.base_env.cube_xy[0], env.base_env.target_xy[0],
                previous_distance, command[0], previous_sent, env.spec,
            )
            close(reward[0], expected_reward, "reward smoothness uses successive sent commands")
            previous_sent = command[0].copy()
            close(obs[:, 6:8], command, "last_action must be the current sent command")
            close(env.last_action, command, "public last_action must describe the sent command")
            # The spatial sensor is still returning the initial frame at t=1..3.
            close(obs[:, :6], obs0[:, :6], "sensor delay must not delay command bookkeeping")
            if index < 2:
                close(env.base_env.ee_xy, ee0, "actuator must remain stationary during queue fill")
            else:
                close(env.base_env.ee_xy, ee0 + commands[0] * env.spec.max_delta_xy,
                      "third step must execute the first command")
                close(env.base_env.last_action, commands[0], "base environment receives executed action")
    finally:
        env.close()
    print("[PASS] Delayed physical action and current sent-command observation remain distinct and aligned.")


def verify_sensing_coordinates() -> None:
    clean = VectorNeroWrapper(16, seed=9, condition=condition())
    noisy = VectorNeroWrapper(16, seed=9, condition=condition(pos_noise_std_m=0.003))
    repeat = VectorNeroWrapper(16, seed=9, condition=condition(pos_noise_std_m=0.003))
    bias = np.array([0.012, -0.010], dtype=np.float32)
    biased = VectorNeroWrapper(16, seed=9, condition=condition(pos_bias_xy_m=bias.tolist()))
    try:
        obs, _ = clean.reset(seed=91)
        obs_noise, _ = noisy.reset(seed=91)
        obs_repeat, _ = repeat.reset(seed=91)
        obs_bias, _ = biased.reset(seed=91)
        close(obs_noise, obs_repeat, "seeded camera noise")
        close(obs_bias[:, :2], obs[:, :2])
        close(obs_bias[:, 2:4], obs[:, 2:4] + bias)
        close(obs_bias[:, 4:6], obs[:, 4:6] - bias)
        close(obs_bias[:, 6:8], obs[:, 6:8])
        noise = obs_noise[:, 2:4] - obs[:, 2:4]
        assert float(np.max(np.abs(noise))) > 1e-4, "configured camera noise had no effect"
        close(obs_noise[:, 4:6] - obs[:, 4:6], -noise,
              "one noisy cube coordinate must be shared by both relative vectors")
        close(obs_noise[:, :2], obs[:, :2])
        close(obs_noise[:, 6:8], obs[:, 6:8])
        action = np.full((16, 2), 0.1, dtype=np.float32)
        _, reward_clean, _, info_clean = clean.step(action)
        _, reward_biased, _, info_biased = biased.step(action)
        close(reward_clean, reward_biased, "camera bias cannot alter true-state reward")
        close(info_clean.final_position_error, info_biased.final_position_error)
        close(clean.base_env.cube_xy, biased.base_env.cube_xy)
    finally:
        for env in (clean, noisy, repeat, biased):
            env.close()
    print("[PASS] Camera noise/bias uses one cube measurement, is seeded, and preserves true physics/reward.")


def verify_randomization_and_dynamics() -> None:
    cfg = load_yaml_config()
    for key, expected in FROZEN_RANDOMIZATION.items():
        assert cfg["randomization"][key] == expected, f"frozen training randomization changed: {key}"
    envs = [VectorNeroWrapper(32, seed=4, use_randomization=True) for _ in range(2)]
    try:
        results = [env.reset(seed=2026)[0] for env in envs]
        close(results[0], results[1])
        ranges = {
            "obs_delay_steps": cfg["randomization"]["obs_delay_steps_range"],
            "act_delay_steps": cfg["randomization"]["act_delay_steps_range"],
            "friction_scale": cfg["randomization"]["friction_scale_range"],
            "cube_mass_scale": cfg["randomization"]["cube_mass_scale_range"],
        }
        for name, (low, high) in ranges.items():
            values = np.asarray(getattr(envs[0], name))
            close(values, getattr(envs[1], name), f"seeded {name}")
            assert np.all((values >= low) & (values <= high)), f"{name} outside frozen distribution"
            assert np.unique(values).size > 1, f"{name} was not sampled per environment"
        rng = np.random.default_rng(8)
        initial_parameters = {name: np.asarray(getattr(envs[0], name)).copy() for name in ranges}
        for step in range(105):
            actions = rng.uniform(-0.5, 0.5, (32, 2)).astype(np.float32)
            left = envs[0].step(actions)
            right = envs[1].step(actions)
            for actual, expected in zip(left[:3], right[:3]):
                close(actual, expected, "seeded randomized rollout including reset")
            if step < 99:
                for name, saved in initial_parameters.items():
                    close(getattr(envs[0], name), saved, f"{name} must remain fixed within an episode")
        assert not np.array_equal(envs[0].friction_scale, initial_parameters["friction_scale"]), \
            "new episodes did not resample domain parameters"
        close(envs[0].friction_scale, envs[0].base_env.friction_scale)
        close(envs[0].cube_mass_scale, envs[0].base_env.cube_mass_scale)
        previous = {name: np.asarray(getattr(envs[0], name)).copy() for name in ranges}
        envs[0].base_env.step_count[:] = 10
        envs[0].base_env.step_count[0] = 99
        _, _, done, _ = envs[0].step(np.zeros((32, 2), dtype=np.float32))
        close(done, [1.0] + [0.0] * 31)
        for name, saved in previous.items():
            close(np.asarray(getattr(envs[0], name))[1:], saved[1:],
                  f"asynchronous reset resampled a continuing lane's {name}")
        assert envs[0].friction_scale[0] != previous["friction_scale"][0], \
            "finished lane did not resample domain parameters"
    finally:
        for env in envs:
            env.close()

    def displacement(*, friction: float = 1.0, mass: float = 1.0, sliding: bool) -> float:
        env = VectorNeroWrapper(1, seed=2, condition=condition(friction_scale=friction, cube_mass_scale=mass))
        try:
            env.reset(seed=2)
            base = env.base_env
            base.ee_xy[:] = [0.30, -0.15] if sliding else [0.39, 0.0]
            base.cube_xy[:] = [0.43, 0.0]
            base.target_xy[:] = [0.58, 0.0]
            base.cube_vel_xy[:] = [0.20, 0.0] if sliding else [0.0, 0.0]
            env.step(np.array([[0.0, 0.0] if sliding else [1.0, 0.0]], dtype=np.float32))
            return float(base.cube_xy[0, 0] - 0.43)
        finally:
            env.close()

    low_friction = displacement(friction=0.65, sliding=True)
    high_friction = displacement(friction=1.35, sliding=True)
    light = displacement(mass=0.70, sliding=False)
    heavy = displacement(mass=1.30, sliding=False)
    assert low_friction > high_friction + 1e-5, "friction scale did not change free sliding"
    assert light > heavy + 1e-5, "cube mass scale did not change contact response"
    print("[PASS] Fixed randomization is reproducible and bounded; friction and mass change actual trajectories.")


def verify_asynchronous_reset() -> None:
    env = VectorNeroWrapper(2, seed=19, use_history=True,
                           condition=condition(obs_delay_steps=2, act_delay_steps=2))
    try:
        env.reset(seed=19)
        for _ in range(3):
            env.step(np.array([[0.10, 0.0], [0.20, 0.0]], dtype=np.float32))
        before = env.reset_indices(np.array([], dtype=np.int64))
        lane1_state = env.base_env.ee_xy[1].copy()
        after = env.reset_indices(np.array([0]))
        close(after[1], before[1], "manual reset changed a continuing lane's observation/history")
        close(env.base_env.ee_xy[1], lane1_state)
        history0 = after[0].reshape(5, 8)
        close(history0, np.repeat(history0[:1], 5, axis=0))
        close(history0[:, 6:8], 0.0)
        ee0 = env.base_env.ee_xy[0].copy()
        next_obs, _, _, _ = env.step(np.array([[0.30, 0.0], [0.40, 0.0]], dtype=np.float32))
        close(env.base_env.ee_xy[0], ee0, "manual reset leaked a command from the preceding episode")
        close(env.base_env.ee_xy[1], lane1_state + [0.004, 0.0],
              "resetting lane 0 must preserve lane 1's pending command")
        close(next_obs[1].reshape(5, 8)[:-1], before[1].reshape(5, 8)[1:])

        # Force only lane 0 to terminate at a known successful true state. The
        # returned history belongs to its NEW episode; metrics belong to the old.
        base = env.base_env
        base.step_count[:] = [env.spec.max_episode_steps - 1, 10]
        base.ee_xy[0] = [0.30, -0.15]
        base.cube_xy[0] = [0.43, 0.0]
        base.target_xy[0] = [0.43, 0.0]
        base.cube_vel_xy[0] = 0.0
        obs, _, done, info = env.step(np.zeros((2, 2), dtype=np.float32))
        close(done, [1.0, 0.0])
        assert bool(info.ever_success[0]), "terminal success was lost during autoreset"
        close(info.final_position_error[0], 0.0)
        assert np.linalg.norm(base.target_xy[0] - base.cube_xy[0]) >= env.spec.min_init_cube_target_dist
        reset_frames = obs[0].reshape(5, 8)
        close(reset_frames, np.repeat(reset_frames[:1], 5, axis=0), "autoreset leaked old history")
        close(reset_frames[:, 6:8], 0.0, "autoreset must clear sent commands")
        ee0 = base.ee_xy[0].copy()
        for _ in range(2):
            env.step(np.full((2, 2), 0.2, dtype=np.float32))
            close(base.ee_xy[0], ee0, "autoreset leaked an old actuator command")
    finally:
        env.close()
    print("[PASS] Asynchronous manual/autoreset clears old history/commands and retains terminal metrics.")


def verify_observation_lifetime() -> None:
    # PPO can hold torch.as_tensor(obs) while calling env.step. An observation
    # returned earlier must stay intact through ring-buffer wraps and resets.
    spec = replace(load_env_spec(), max_episode_steps=4)
    for use_history in (False, True):
        env = VectorNeroWrapper(3, spec=spec, seed=13, use_history=use_history,
                               use_randomization=True)
        snapshots: list[tuple[np.ndarray, np.ndarray]] = []
        try:
            obs, _ = env.reset(seed=13)
            snapshots.append((obs, obs.copy()))
            for step in range(12):
                obs, _, _, _ = env.step(np.full((3, 2), 0.05 * (step % 4), dtype=np.float32))
                snapshots.append((obs, obs.copy()))
                for returned, saved in snapshots:
                    close(returned, saved, "step modified a previously returned observation")
            env.reset_indices(np.array([1]))
            env.reset(seed=14)
            for returned, saved in snapshots:
                close(returned, saved, "reset modified a previously returned observation")
        finally:
            env.close()
    print("[PASS] Returned observations remain immutable through later steps, buffer wraps and resets.")


def verify_group_switches() -> None:
    cfg = load_yaml_config()
    for group, (use_history, use_randomization) in GROUP_FLAGS.items():
        assert cfg["ablation_groups"][group]["use_history"] is use_history
        assert cfg["ablation_groups"][group]["use_randomization"] is use_randomization
        env = make_ablation_env(group, num_envs=4, seed=7)
        try:
            obs, _ = env.reset(seed=7)
            assert env.use_history is use_history and env.use_randomization is use_randomization
            expected_dim = 40 if use_history else 8
            assert obs.shape == (4, expected_dim) and env.obs_dim == expected_dim
            obs, reward, done, _ = env.step(np.zeros((4, 2), dtype=np.float32))
            assert obs.shape == (4, expected_dim) and obs.dtype == np.float32
            assert np.all(np.isfinite(obs)) and np.all(np.isfinite(reward))
            assert done.shape == (4,)
            if not use_randomization:
                close(env.obs_delay_steps, 0)
                close(env.act_delay_steps, 0)
                close(env.friction_scale, 1.0)
                close(env.cube_mass_scale, 1.0)
        finally:
            env.close()
    print("[PASS] Shared B/C/D factory applies the correct randomization/history switches and 8/40 dimensions.")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_artifact_provenance(summary: dict[str, Any], checkpoint: Path) -> None:
    assert summary["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest(), \
        f"checkpoint changed since training: {checkpoint.name}"
    config_path = PROJECT_ROOT / "configs" / "default.yaml"
    assert summary["config_sha256"] == hashlib.sha256(config_path.read_bytes()).hexdigest(), \
        "training configuration changed since the policy was trained"
    # Keep verification lightweight: compare real source bytes without importing
    # the PyTorch trainer. Documentation and package export files are excluded.
    expected_sources = {
        "wrappers/core.py", "wrappers/train_ablation.py", "train/vector_env.py",
        "train/networks.py", "train/train_ppo.py", "env/interface_spec.py",
        "env/nero_push_base_env.py",
    }
    sources = summary["source_provenance"]
    assert set(sources) == expected_sources, "training source provenance is incomplete"
    for relative, recorded in sources.items():
        actual = hashlib.sha256((PROJECT_ROOT / relative).read_bytes()).hexdigest()
        assert recorded["sha256"] == actual, f"training source changed after training: {relative}"
    fingerprint_content = {
        "group": summary["group"], "seed": summary["seed"],
        "config_sha256": summary["config_sha256"],
        "training_config": summary["training_config"],
        "resolved_env_spec": summary["resolved_env_spec"],
        "algorithm_sources": {path: record["algorithm_sha256"] for path, record in sources.items()},
    }
    fingerprint = hashlib.sha256(json.dumps(fingerprint_content, sort_keys=True).encode("utf-8")).hexdigest()
    assert summary["run_fingerprint"] == fingerprint, "training provenance fingerprint is inconsistent"


def verify_policy_closed_loop(policy: FrozenMLPPolicy) -> None:
    """Exercise the saved policy through a complete episode in its actual wrapper."""
    env = make_ablation_env(policy.group, num_envs=32, seed=policy.seed + 61000)
    try:
        obs, _ = env.reset(seed=policy.seed + 61000)
        for step in range(env.spec.max_episode_steps):
            # The frozen interface normalizes inputs and applies tanh after every
            # layer. Batch the same arithmetic to avoid 32 Python calls per step.
            action = (obs - policy.obs_mean) / np.maximum(policy.obs_std, 1e-6)
            for weight, bias in zip(policy.weights, policy.biases):
                action = np.tanh(action @ weight + bias)
            action = action.astype(np.float32)
            if step == 0:
                close(action[0], policy.act(obs[0]), "batched inference differs from FrozenMLPPolicy.act", atol=1e-5)
            assert action.shape == (32, 2)
            assert np.all(np.isfinite(action)) and np.all(np.abs(action) <= 1.0 + 1e-6)
            obs, reward, done, info = env.step(action)
            assert obs.shape == (32, 40 if policy.use_history else 8)
            assert np.all(np.isfinite(obs)) and np.all(np.isfinite(reward))
            assert np.all(np.isfinite(info.final_position_error))
            assert np.all(info.final_position_error >= 0.0)
            if step < env.spec.max_episode_steps - 1:
                close(done, 0.0, "unexpected early terminal boundary")
        close(done, 1.0, "every lane must finish its complete 100-step episode")
        assert info.ever_success.shape == (32,)
        assert np.all((info.completion_steps >= 1) & (info.completion_steps <= env.spec.max_episode_steps))
        assert np.all(np.isfinite(info.completion_time_sec))
        assert np.all((info.completion_time_sec > 0) &
                      (info.completion_time_sec <= env.spec.max_episode_steps * env.spec.control_dt + 1e-6))
    finally:
        env.close()


def verify_checkpoints() -> None:
    cfg = load_yaml_config()
    spec = load_env_spec()
    for name, expected in FROZEN_REWARD.items():
        assert getattr(spec, name) == expected, f"frozen reward changed: {name}"
    assert cfg["training"]["total_env_steps"] == 20_000_000
    assert cfg["training"]["num_envs"] == 2048
    required = []
    for group in GROUP_FLAGS:
        directory = PROJECT_ROOT / "checkpoints" / group
        required.extend(directory / f"seed_{seed}{suffix}" for seed in range(3)
                        for suffix in (".npz", "_history.json", "_summary.json"))
        required.extend([directory / f"{group}_summary.json", directory / f"{group}_training_curves.png"])
    missing = [str(path.relative_to(PROJECT_ROOT)) for path in required if not path.is_file()]
    assert not missing, "Missing required final training outputs:\n  " + "\n  ".join(missing)

    baseline = read_json(PROJECT_ROOT / "checkpoints" / "group_A" / "group_A_summary.json")["runs"][0]
    rng = np.random.default_rng(24)
    for group, (use_history, use_randomization) in GROUP_FLAGS.items():
        directory = PROJECT_ROOT / "checkpoints" / group
        aggregate = read_json(directory / f"{group}_summary.json")
        assert aggregate["group"] == group and sorted(aggregate["trained_seeds"]) == [0, 1, 2]
        runs = aggregate["runs"]
        assert len(runs) == 3 and sorted(run["seed"] for run in runs) == [0, 1, 2]
        for seed in range(3):
            policy = FrozenMLPPolicy.from_npz(directory / f"seed_{seed}.npz")
            summary = read_json(directory / f"seed_{seed}_summary.json")
            history = read_json(directory / f"seed_{seed}_history.json")
            verify_artifact_provenance(summary, directory / f"seed_{seed}.npz")
            assert policy.group == group and policy.seed == seed
            assert policy.use_history is use_history and policy.history_len == 5
            assert policy.activation == "tanh"
            dims = [40, 242, 242, 2] if use_history else [8, 256, 256, 2]
            params = count_mlp_params(dims[0], dims[1:-1], 2)
            assert len(policy.weights) == len(policy.biases) == 3
            for index, (weight, bias) in enumerate(zip(policy.weights, policy.biases)):
                assert weight.shape == (dims[index], dims[index + 1])
                assert bias.shape == (dims[index + 1],)
                assert np.all(np.isfinite(weight)) and np.all(np.isfinite(bias))
            assert policy.obs_mean.shape == policy.obs_std.shape == (dims[0],)
            assert np.all(np.isfinite(policy.obs_mean)) and np.all(np.isfinite(policy.obs_std))
            assert np.all(policy.obs_std > 0)
            probes = rng.normal(0.0, 0.1, size=(8, dims[0])).astype(np.float32)
            actions = np.stack([policy.act(obs) for obs in probes])
            assert actions.shape == (8, 2) and np.all(np.isfinite(actions))
            assert np.all(np.abs(actions) <= 1.0 + 1e-6)
            assert float(np.max(np.ptp(actions, axis=0))) > 1e-6, f"constant policy: {group}/{seed}"
            assert summary["group"] == group and summary["seed"] == seed
            assert summary["use_history"] is use_history
            assert summary["use_randomization"] is use_randomization
            assert summary["policy_params"] == params
            assert summary["resolved_env_spec"] == json.loads(json.dumps(asdict(spec))), \
                f"resolved environment differs from the frozen spec: {group}/{seed}"
            assert summary["randomization_config"] == (cfg["randomization"] if use_randomization else {})
            assert summary["training_config"]["requested_env_steps"] == 20_000_000
            assert summary["training_config"]["normalize_rewards"] is False
            for name, expected in FROZEN_REWARD.items():
                assert summary["reward_weights"][name] == expected, f"{group}/{seed}: {name}"
            # All groups inherit the same PPO settings, including no BC warm start.
            for key in ("num_envs", "unroll_length", "num_minibatches", "batch_size", "update_epochs",
                        "learning_rate", "gamma", "gae_lambda", "clip_epsilon", "entropy_coef"):
                assert summary[key] == baseline[key], f"{group}/{seed} differs from Group A: {key}"
            assert not summary["bc_warm_start"], "BC was not used for frozen Group A"
            rollout = summary["num_envs"] * summary["unroll_length"]
            expected_updates = math.ceil(20_000_000 / rollout)
            assert summary["updates"] == expected_updates
            assert summary["total_env_steps"] == expected_updates * rollout
            assert summary["total_env_steps"] == baseline["total_env_steps"]
            assert len(history) == expected_updates
            for index, record in enumerate(history, 1):
                assert record["update"] == index and record["env_steps"] == index * rollout
                for key in ("mean_step_reward", "running_success_rate", "policy_loss", "value_loss", "entropy"):
                    assert math.isfinite(float(record[key])), f"non-finite training log: {group}/{seed}/{key}"
            assert 0.0 <= summary["final_running_success_rate"] <= 1.0
            assert summary["training_episodes"] > 0 and summary["wall_clock_sec"] > 0
            evaluation = summary["deterministic_eval"]
            assert evaluation["episodes"] >= 100
            assert 0.0 <= evaluation["success_rate"] <= 1.0
            assert math.isfinite(evaluation["mean_final_error_cm"]) and evaluation["mean_final_error_cm"] >= 0.0
            assert 0.0 <= evaluation["mean_completion_time_sec"] <= spec.control_dt * spec.max_episode_steps + 1e-6
            aggregate_run = next(run for run in runs if run["seed"] == seed)
            assert aggregate_run == summary, f"aggregate/per-seed summary mismatch: {group}/{seed}"
            verify_policy_closed_loop(policy)
    print("[PASS] Nine final policies pass 32-lane closed-loop episodes; source/config/checkpoint hashes agree.")
    print("[PASS] Matched PPO/rewards/20M budgets, per-update records, evaluations and summaries are complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-checkpoints", action="store_true",
                        help="Development only: skip all trained-model checks; cannot certify a handoff.")
    args = parser.parse_args()
    print("=" * 76)
    print("Nero Planar Pushing — Stage 3 Handoff Verification")
    print("=" * 76)
    verify_queue_timing()
    verify_history_order()
    verify_nominal_equivalence()
    verify_sent_action_and_physical_delay()
    verify_sensing_coordinates()
    verify_randomization_and_dynamics()
    verify_asynchronous_reset()
    verify_observation_lifetime()
    verify_group_switches()
    if args.skip_checkpoints:
        print("DEVELOPMENT CHECKS ONLY: checkpoints explicitly skipped; Stage 3 handoff is NOT certified.")
    else:
        verify_checkpoints()
        print("STAGE 3 OK — Nine policies verified; ready for `stage-3-ablation-ready`.")


if __name__ == "__main__":
    main()
