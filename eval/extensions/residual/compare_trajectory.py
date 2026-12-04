"""Record a paired MuJoCo trajectory and the learned action correction."""
import argparse
import csv
from pathlib import Path

import numpy as np

from env.interface_spec import FrozenMLPPolicy, load_yaml_config
from env.nero_push_base_env import NeroPushBaseEnv
from eval.residual_suite import GeometricPolicy
from eval.stage3_frames import Stage3Frames
from train.residual_actions import CORRECTION_SCALE, compose_residual, geometric_action


def trace(env, condition, seed, model):
    env.set_dynamics_scales(friction_scale=condition["friction_scale"],
                            cube_mass_scale=condition.get("cube_mass_scale", 1.0))
    obs, info = env.reset(seed=seed)
    frames = Stage3Frames(condition, seed, model)
    sent = np.zeros(2, np.float32)
    for step in range(env.spec.max_episode_steps):
        observation = frames.observe(obs, sent, first=step == 0)
        base = geometric_action(observation)
        if model.group == "group_geometry":
            correction = np.zeros_like(base)
            sent = base
        else:
            correction = model.act(observation)
            sent = compose_residual(observation, correction)
        executed = frames.execute(sent)
        obs, _, done, timeout, info = env.step(executed)
        yield [model.group, step + 1, (step + 1)*env.spec.control_dt, *info["cube_xy"], *info["ee_xy"],
               *info["target_xy"], *base, *(CORRECTION_SCALE * correction), *sent, *executed,
               info["final_position_error"], info["first_success_step"]]
        if done or timeout:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("layout", type=int)
    parser.add_argument("condition")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    model = FrozenMLPPolicy.from_npz(args.model)
    assert model.group == "group_G"
    settings = load_yaml_config()["evaluation"]["held_out_conditions"][args.condition]
    env = NeroPushBaseEnv(backend="mujoco")
    try:
        with args.out.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["method","step","time_s","cube_x_m","cube_y_m","ee_x_m","ee_y_m",
                             "target_x_m","target_y_m","geometry_x","geometry_y","correction_x","correction_y",
                             "sent_x","sent_y","executed_x","executed_y","position_error_m","first_hit_step"])
            for policy in (GeometricPolicy(),model):
                writer.writerows(trace(env,settings,args.layout,policy))
    finally:
        env.close()


if __name__ == "__main__":
    main()
