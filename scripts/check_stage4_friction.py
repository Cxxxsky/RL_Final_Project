"""Check that the requested scale reaches the physical cube-table contacts."""
import numpy as np

from env.interface_spec import load_yaml_config
from env.nero_push_base_env import NeroPushBaseEnv
from eval.held_out import configure_dynamics


def main():
    env = NeroPushBaseEnv(backend="mujoco")
    conditions = load_yaml_config()["evaluation"]["held_out_conditions"]
    try:
        model = env._mj_model
        pair = {model.geom("cube_geom").id, model.geom("table_plane").id}
        for name in ("nominal", "combined_perturbations", "nominal"):
            settings = conditions[name]
            configure_dynamics(env, settings)
            env.reset(seed=50008)
            for _ in range(5):
                env.step(np.zeros(2, np.float32))
            friction = [c.friction[0] for c in env._mj_data.contact if set(c.geom) == pair]
            expected = env.spec.sliding_friction * settings["friction_scale"]
            assert friction, "Expected a cube-table contact"
            np.testing.assert_allclose(friction, expected)
            print(f"{name}: cube-table sliding friction = {expected:.2f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
