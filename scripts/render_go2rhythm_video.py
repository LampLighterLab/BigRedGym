"""Record a Go2Rhythm 60-to-90 BPM squat with measured telemetry and metronome audio.

Run with the optional ``imageio-ffmpeg`` package in the environment.
The offscreen MuJoCo camera and Pillow overlay follow the Assignment 6 recorder
from 6dede2d. Passing --load_run records Policy C from a saved run.
"""

import argparse
import copy
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave

from imageio_ffmpeg import write_frames
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from gym import GYM_ROOT_DIR
from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.utils.helpers import get_load_path
from gym.utils.task_registry import task_registry
from scripts import evaluate_go2rhythm as rhythm


TASK = "go2rhythm"
FREQ_BEFORE, FREQ_AFTER = 1.0, 1.5
SWITCH_S, DURATION_S, FPS = 10.0, 18.0, 25
WIDTH, SCENE_H, HEIGHT = 960, 540, 656


def reference(time_s, amplitude):
    phase, amp = rhythm.schedule(time_s, FREQ_BEFORE, amplitude, rhythm.STAND_S)
    freq = FREQ_BEFORE
    if time_s >= SWITCH_S:
        freq = FREQ_AFTER
        cycles_before = FREQ_BEFORE * (SWITCH_S - rhythm.STAND_S)
        phase = math.tau * (cycles_before + freq * (time_s - SWITCH_S))
    return phase, amp, freq


def beat_times():
    return np.concatenate(
        [
            np.arange(rhythm.STAND_S, SWITCH_S, 1 / FREQ_BEFORE),
            np.arange(SWITCH_S, DURATION_S, 1 / FREQ_AFTER),
        ]
    )


def write_metronome(path, beats):
    rate = 48_000
    audio = np.zeros(round(rate * DURATION_S), dtype="<i2")
    t = np.arange(round(0.045 * rate)) / rate
    envelope = np.minimum(t / 0.002, 1.0) * np.exp(-t / 0.009)
    click = (16_000 * envelope * np.sin(math.tau * 1_250 * t)).astype("<i2")
    for beat in beats:
        start = round(beat * rate)
        audio[start : start + len(click)] = click
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(audio.tobytes())


@lru_cache
def font(size):
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def label_frame(frame, label, time_s, bpm, on_beat, measured, target, tilt, feet, fell):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#102133")
    image.paste(Image.fromarray(frame))
    draw = ImageDraw.Draw(image, "RGBA")
    draw.rectangle((0, 0, WIDTH, 62), fill=(11, 24, 39, 222))
    draw.text((24, 15), f"Go2 rhythm squat  /  {label}", font=font(26), fill="white")
    draw.text(
        (WIDTH - 24, 20), f"{time_s:05.2f} s", font=font(20), fill="white", anchor="ra"
    )
    beat_color = "#79f4d6" if on_beat else "#698396"
    draw.ellipse((670, 25, 682, 37), fill=beat_color)
    draw.text((696, 18), f"{bpm:.0f} BPM", font=font(22), fill="white")
    draw.line((0, SCENE_H, WIDTH, SCENE_H), fill="#55758d", width=2)

    metrics = (
        ("MEASURED HEIGHT", f"{100 * measured:.1f} cm", "#79f4d6"),
        ("TARGET HEIGHT", f"{100 * target:.1f} cm", "#e1ecf3"),
        ("BODY TILT", f"{tilt:.1f}\N{DEGREE SIGN}", "#e1ecf3"),
        ("LOADED FEET", f"{feet} / 4", "#e1ecf3"),
    )
    for x, (name, value, color) in zip((24, 272, 512, 714), metrics):
        draw.text((x, SCENE_H + 15), name, font=font(16), fill="#9ab4c7")
        draw.text((x, SCENE_H + 41), value, font=font(29), fill=color)
    if fell:
        status, color = "Fall detected", "#ff9888"
    elif time_s < rhythm.STAND_S:
        status, color = "Settling", "#9ab4c7"
    else:
        status, color = "Base clear of ground", "#79f4d6"
    draw.text((24, SCENE_H + 87), status, font=font(16), fill=color)
    return np.asarray(image)


@torch.no_grad()
def record(args, writer, beats, label):
    env_cfg, train_cfg = copy.deepcopy(
        task_registry.get_cfgs(
            TASK, original_cfg=args.load_run is not None, load_run=args.load_run
        )
    )
    env_cfg.seed = args.seed
    env_cfg.env.num_envs = 1
    env_cfg.env.episode_length_s = DURATION_S + 5
    env_cfg.commands.resampling_time = env_cfg.env.episode_length_s
    env_cfg.commands.tempo_switch_prob = 0.0
    env_cfg.push_robots.toggle = False
    env_cfg.init_state.reset_mode = "reset_to_basic"
    apply_domain_randomization_override(env_cfg, "off")
    train_cfg.runner.device = "cpu"
    train_cfg.runner.resume = False
    train_cfg.logging.enable_local_saving = False
    train_cfg.log_dir = None
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)

    env = task_registry.make_env(TASK, env_cfg, "cpu", True, "mujoco")
    try:
        checkpoint = None
        if args.load_run is None:
            ik_pd = rhythm.StandingIkPd(env)
        else:
            checkpoint = get_load_path(
                train_cfg.runner.experiment_name,
                train_cfg.runner.load_run,
                args.checkpoint,
            )
            runner = task_registry.make_alg_runner(env, train_cfg)
            runner.load(checkpoint, load_optimizer=False)
            runner.switch_to_eval()

        model, data = env._backend._mjm, env._backend._datas[0]
        model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, SCENE_H
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        # A fixed view exposes any horizontal drift over the checkerboard.
        camera.lookat[:] = (data.qpos[0], data.qpos[1], rhythm.CENTER - 0.08)
        camera.azimuth, camera.elevation, camera.distance = 145, -18, 1.2

        fall_time = None
        samples, foot_xy = [], []
        frame_number = 0
        total_steps = round(DURATION_S / env.dt)
        with mujoco.Renderer(model, height=SCENE_H, width=WIDTH) as renderer:
            for k in range(total_steps + 1):
                time_s = k * env.dt
                phase, amp, freq = reference(time_s, args.amp_m)
                env.commands.zero_()
                env.squat_phase.fill_(phase % math.tau)
                env.squat_freq.fill_(freq)
                env.squat_amp.fill_(amp)
                env.squat_center.fill_(rhythm.CENTER)
                env._update_rhythm_reference()

                measured = env.base_height.item()
                target = env.base_height_command.item()
                up_z = (1 - 2 * env.root_states[0, 3:5].square().sum()).clamp(-1, 1)
                tilt = math.degrees(math.acos(up_z.item()))
                loads = env.contact_forces[0, env.feet_indices, 2]
                feet = int((loads > rhythm.CONTACT_N).sum())
                if fall_time is None and env.terminated.item():
                    fall_time = time_s
                samples.append((time_s, measured, target, tilt, feet))
                foot_xy.append(
                    env._rigid_body_pos[0, env.feet_indices, :2].numpy().copy()
                )

                while (
                    frame_number < round(DURATION_S * FPS)
                    and frame_number / FPS <= time_s + 1e-9
                ):
                    frame_time = frame_number / FPS
                    renderer.update_scene(data, camera=camera)
                    since_beat = frame_time - beats
                    on_beat = bool(np.any((since_beat >= -1e-9) & (since_beat < 0.1)))
                    writer.send(
                        label_frame(
                            renderer.render(),
                            label,
                            frame_time,
                            freq * 60,
                            on_beat,
                            measured,
                            target,
                            tilt,
                            feet,
                            fall_time is not None,
                        )
                    )
                    frame_number += 1
                if k < total_steps:
                    if checkpoint is None:
                        ik_pd.set_targets()
                    else:
                        runner.set_actions(
                            runner.actor_cfg["actions"], runner.get_inference_actions()
                        )
                    env.step()

        if frame_number != round(DURATION_S * FPS):
            raise RuntimeError(f"Unexpected frame count {frame_number}")
        return summarize(samples, foot_xy, fall_time) | {
            "checkpoint": checkpoint,
            "control_dt_s": env.dt,
            "physics_dt_s": float(model.opt.timestep),
            "video_frames": frame_number,
        }
    finally:
        env._backend.close()


def summarize(samples, foot_xy, fall_time):
    first_beat = np.searchsorted(np.asarray(samples)[:, 0], rhythm.STAND_S)
    time, measured, target, tilt, feet = np.asarray(samples[first_beat:]).T
    foot_xy = np.asarray(foot_xy[first_beat:])
    segments = []
    for bpm, mask in [(60, time < SWITCH_S), (90, time >= SWITCH_S)]:
        segments.append(
            {
                "bpm": bpm,
                "min_height_m": float(measured[mask].min()),
                "max_height_m": float(measured[mask].max()),
                "height_rmse_m": float(
                    np.sqrt(np.mean((measured[mask] - target[mask]) ** 2))
                ),
                "max_tilt_deg": float(tilt[mask].max()),
                "all_feet_loaded_fraction": float(np.mean(feet[mask] == 4)),
            }
        )
    return {
        "fell": fall_time is not None,
        "first_base_contact_s": fall_time,
        "min_loaded_feet": int(feet.min()),
        "max_foot_xy_displacement_m": float(
            np.linalg.norm(foot_xy - foot_xy[0], axis=2).max()
        ),
        "segments": segments,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--load_run", help="saved Policy C run to record instead of IK/PD"
    )
    parser.add_argument("--checkpoint", type=int, default=-1)
    parser.add_argument("--amp_m", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0.0 < args.amp_m <= 0.06:
        parser.error("--amp_m must be in (0, 0.06]")
    if args.load_run is None and args.checkpoint != -1:
        parser.error("--checkpoint requires --load_run")
    label = "IK/PD baseline" if args.load_run is None else "Policy C"
    if args.output is None:
        if args.load_run is None:
            directory, filename = "ik-pd", "stance_squat_ik_pd_baseline_sim.mp4"
        else:
            directory, filename = "policy-c", "stance_squat_policyC_sim.mp4"
        args.output = Path(
            GYM_ROOT_DIR, "logs", "go2rhythm_eval", directory, "video", filename
        )
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must name an MP4")

    import gym.envs  # noqa: F401

    beats = beat_times()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        audio, video = Path(work) / "click.wav", Path(work) / "recording.mp4"
        write_metronome(audio, beats)
        writer = write_frames(
            str(video),
            (WIDTH, HEIGHT),
            fps=FPS,
            codec="libx264",
            quality=8,
            audio_path=str(audio),
            audio_codec="aac",
            output_params=["-movflags", "+faststart"],
        )
        writer.send(None)
        try:
            report = record(args, writer, beats, label)
        finally:
            writer.close()
        video.replace(args.output)

    source = Path(rhythm.__file__)
    report.update(
        {
            "video": str(args.output.resolve()),
            "controller": label,
            "seed": args.seed,
            "amplitude_m": args.amp_m,
            "center_m": rhythm.CENTER,
            "switch_s": SWITCH_S,
            "duration_s": DURATION_S,
            "beat_times_s": beats.tolist(),
            "revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=GYM_ROOT_DIR, text=True
            ).strip(),
            "evaluator_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
    )
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
