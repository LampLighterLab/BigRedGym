"""Replay a Go2 PPO checkpoint in MuJoCo CPU and write a viewable GIF."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Destination GIF")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if args.output.suffix.lower() != ".gif":
        parser.error("--output must end in .gif")

    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    from PIL import Image, ImageDraw
    import torch

    from scripts.train import get_train_args, setup

    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    feedback = checkpoint.get("environment_training_state", {}).get(
        "handstand_pitch_feedback"
    )
    train_args = get_train_args(
        [
            "--task",
            "go2handstand",
            "--handstand-reset-curriculum",
            "--handstand-one-shot",
            "--headless",
            "--device",
            "cpu",
            "--num_envs",
            "1",
            "--disable_wandb",
            "--seed",
            str(args.seed),
            "--run_name",
            f"render_{args.checkpoint.parent.name}",
        ]
    )
    train_args.handstand_pitch_feedback = feedback is not None
    _, runner = setup(train_args)
    runner.load(str(args.checkpoint), load_optimizer=False)
    runner.switch_to_eval()
    env = runner.env
    if feedback is not None:
        env._pitch_settings = feedback
    backend = env._backend
    try:
        with torch.inference_mode():
            env._reset_idx(torch.ones(1, dtype=torch.bool))
            model, data = backend._model_for_env(0), backend._datas[0]
            camera = mujoco.MjvCamera()
            camera.lookat[:] = (0, 0, 0.34)
            camera.distance = 1.7
            camera.azimuth = 125
            camera.elevation = -14
            height, width = 420, 640
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
            model.vis.global_.offheight = max(model.vis.global_.offheight, height)
            frames = []
            fps = 20
            frame_stride = max(1, round(1 / (env.dt * fps)))
            with mujoco.Renderer(model, height=height, width=width) as renderer:
                for step in range(int(env.max_episode_length) + 1):
                    done = step > 0 and bool(env.terminated[0] | env.timed_out[0])
                    if step % frame_stride == 0 or done:
                        renderer.update_scene(data, camera=camera)
                        frame = Image.fromarray(renderer.render())
                        draw = ImageDraw.Draw(frame)
                        draw.rectangle((0, 0, width, 29), fill="#15202b")
                        draw.text(
                            (10, 8),
                            f"Go2 PPO {runner.it}  |  {step * env.dt:.2f} s  |  "
                            f"best hold {float(env._best_hold[0]):.2f} s",
                            fill="white",
                        )
                        frames.append(frame)
                    if done or step == int(env.max_episode_length):
                        break
                    runner.set_actions(
                        runner.actor_cfg["actions"],
                        runner.get_inference_actions(),
                        runner.actor_cfg["disable_actions"],
                    )
                    env.step()
            args.output.parent.mkdir(parents=True, exist_ok=True)
            frames[0].save(
                args.output,
                save_all=True,
                append_images=frames[1:],
                duration=round(1000 / fps),
                loop=0,
            )
    finally:
        backend.close()
    print(f"MuJoCo GIF: {args.output}", flush=True)


if __name__ == "__main__":
    main()
