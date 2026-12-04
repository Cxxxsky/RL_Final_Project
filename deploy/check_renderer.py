"""Record the OpenGL renderer of an actual nonempty top_cam frame."""
from OpenGL import GL
from env.nero_push_base_env import NeroPushBaseEnv

def main():
    env = NeroPushBaseEnv(backend="mujoco")
    try:
        env.reset(seed=2)
        image = env.render(camera_name="top_cam")
        renderer = GL.glGetString(GL.GL_RENDERER)
        if image.shape != (480, 640, 3) or not image.max() > image.min() or not renderer:
            raise RuntimeError("Invalid image or no active OpenGL renderer")
        print(renderer.decode(), image.shape, flush=True)
    finally:
        env.close()

if __name__ == "__main__":
    main()
