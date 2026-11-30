# AI-assisted: offscreen MP4 recorder for go2boxstep runs, so every training
# run in the train/evaluate loop gets a video next to its checkpoints.
"""Record one robot doing the box step to an MP4 (no viewer window).

Usage:
    uv run --frozen scripts/record_boxstep.py --load_run <run> [--num_boxes 2]
    uv run --frozen scripts/record_boxstep.py --reference_only

Writes logs/<experiment>/<run>/<run>_boxstep.mp4 (or logs/boxstep_reference.mp4
with --reference_only). Needs ffmpeg on PATH. Uses the same env settings as
scripts/evaluate_boxstep.py (robot starts on beat 1, no pushes).
"""

import argparse
import math
import os
import shutil
import subprocess
import sys

import mujoco
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scripts.evaluate_boxstep as evaluate  # noqa: E402

FRAME_WIDTH = 960
FRAME_HEIGHT = 540
FRAMES_PER_SECOND = 25


def get_record_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load_run", type=str, default=None)
    parser.add_argument("--checkpoint", type=int, default=-1)
    parser.add_argument("--num_boxes", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--reference_only", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def find_model(env):
    """Return the MjModel used by robot 0 (per-robot when link masses vary)."""
    backend = env._backend
    models = getattr(backend, "_models", None)
    return models[0] if models else backend._mjm


def make_camera(env):
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance = 1.6
    camera.azimuth = 135.0
    camera.elevation = -20.0
    camera.lookat[:] = env.root_states[0, :3].cpu().numpy()
    return camera


def start_encoder(path):
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not on PATH")
    return subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{FRAME_WIDTH}x{FRAME_HEIGHT}",
            "-r",
            str(FRAMES_PER_SECOND),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            path,
        ],
        stdin=subprocess.PIPE,
    )


def main():
    args = get_record_args()
    eval_argv = ["--headless", "--num_envs=1", f"--seed={args.seed}"]
    eval_argv += [f"--num_boxes={args.num_boxes}", f"--checkpoint={args.checkpoint}"]
    if args.reference_only:
        eval_argv.append("--reference_only")
    if args.load_run:
        eval_argv.append(f"--load_run={args.load_run}")
    with torch.no_grad():
        env, runner, rollout_s = evaluate.build_env_and_runner(
            evaluate.get_evaluation_args(eval_argv)
        )
        if args.output:
            path = args.output
        elif args.reference_only or not args.load_run:
            path = "logs/boxstep_reference.mp4"
        else:
            path = os.path.join(
                "logs", "go2boxstep", args.load_run, f"{args.load_run}_boxstep.mp4"
            )
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        model = find_model(env)
        # The offscreen buffer must be at least the frame size.
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, FRAME_WIDTH)
        model.vis.global_.offheight = max(model.vis.global_.offheight, FRAME_HEIGHT)
        data = env._backend._datas[0]
        # Brighter headlight; collision geoms are what the headless model keeps.
        model.vis.headlight.ambient[:] = [0.45, 0.45, 0.45]
        model.vis.headlight.diffuse[:] = [0.7, 0.7, 0.7]
        renderer = mujoco.Renderer(model, FRAME_HEIGHT, FRAME_WIDTH)
        scene_option = mujoco.MjvOption()
        scene_option.geomgroup[:] = 1  # show every geom group, floor included
        scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        camera = make_camera(env)
        encoder = start_encoder(path)
        steps_per_frame = max(1, round(1.0 / (env.dt * FRAMES_PER_SECOND)))

        evaluate.restart_box_clock(env)
        for step in range(int(math.ceil(rollout_s / env.dt))):
            if runner is not None:
                runner.set_actions(
                    runner.actor_cfg["actions"],
                    runner.get_inference_actions(),
                    runner.actor_cfg["disable_actions"],
                )
            env.step()
            if step % steps_per_frame:
                continue
            # Follow the body smoothly in x/y; keep the camera height fixed.
            base = env.root_states[0, :3].cpu().numpy()
            camera.lookat[:2] += 0.2 * (base[:2] - camera.lookat[:2])
            camera.lookat[2] = 0.25
            renderer.update_scene(data, camera, scene_option=scene_option)
            encoder.stdin.write(renderer.render().tobytes())
        encoder.stdin.close()
        encoder.wait()
        renderer.close()
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
