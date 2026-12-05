"""Shared helpers for the Go2Rhythm demo renderers: env, offscreen view, ffmpeg.

Importing this module picks an OpenGL backend, so import it before mujoco.
On WSL, WSLg's GPU OpenGL path returned black or garbage offscreen frames and
Mesa's software rasterizer worked, so the Mesa variables are set there unless
already given. Elsewhere MUJOCO_GL is left to the user: glfw with a display,
egl on a headless GPU machine, osmesa on CPU only.
"""

import copy
import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

if "microsoft" in platform.uname().release.lower():
    os.environ.setdefault("MUJOCO_GL", "glfw")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")

REPO = Path(os.environ.get("BIGREDGYM", Path(__file__).resolve().parents[2]))
MEDIA_DIR = REPO / "logs" / "go2rhythm_media"
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402  (font files only)
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import ImageFont  # noqa: E402

import gym.envs  # noqa: E402,F401
from gym.envs.base.domain_randomization import (  # noqa: E402
    apply_domain_randomization_override,
)
from gym.utils.helpers import get_load_path, set_seed  # noqa: E402
from gym.utils.task_registry import task_registry  # noqa: E402

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONT_DIR / name), size)


def refined_min_time(t, y):
    """Time of the minimum of y, refined below the sample step by a parabola fit.

    A plain argmin would quantize squat-bottom times to the 20 ms control step.
    """
    k = int(np.argmin(y))
    if 0 < k < len(y) - 1:
        den = y[k - 1] - 2 * y[k] + y[k + 1]
        if den > 0:
            return float(t[k] + 0.5 * (y[k - 1] - y[k + 1]) / den * (t[1] - t[0]))
    return float(t[k])


def find_ffmpeg(explicit=None):
    """ffmpeg from --ffmpeg, FFMPEG, PATH, or the imageio-ffmpeg package."""
    explicit = explicit or os.environ.get("FFMPEG")
    if explicit:
        return explicit
    if shutil.which("ffmpeg"):
        return shutil.which("ffmpeg")
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def build_env(load_run, task, seconds, seed, *, controller="ppo"):
    """One deterministic CPU robot with optional saved config, no DR or pushes."""
    env_cfg, train_cfg = copy.deepcopy(
        task_registry.get_cfgs(
            task, original_cfg=load_run is not None, load_run=load_run
        )
    )
    env_cfg.env.num_envs = 1
    env_cfg.env.episode_length_s = seconds + 5
    env_cfg.commands.resampling_time = seconds + 5
    env_cfg.commands.tempo_switch_prob = 0.0
    env_cfg.push_robots.toggle = False
    env_cfg.init_state.reset_mode = "reset_to_basic"
    apply_domain_randomization_override(env_cfg, "off")
    env_cfg.seed = seed
    train_cfg.runner.device = "cpu"
    train_cfg.runner.resume = False
    train_cfg.logging.enable_local_saving = False
    train_cfg.log_dir = None
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    set_seed(seed)
    env = task_registry.make_env(task, env_cfg, "cpu", True, "mujoco")
    if controller == "ik-pd":
        return env, None, None
    try:
        runner = task_registry.make_alg_runner(env, train_cfg)
        path = Path(
            get_load_path(
                name=train_cfg.runner.experiment_name, load_run=load_run, checkpoint=-1
            )
        )
        runner.load(path, load_optimizer=False)
        runner.switch_to_eval()
    except Exception:
        env._backend.close()
        raise
    return env, runner, path


def provenance(checkpoint):
    git = ["git", "-C", str(REPO)]
    return {
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "checkpoint_sha256": (
            hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            if checkpoint is not None
            else None
        ),
        "bigredgym_revision": subprocess.check_output(
            git + ["rev-parse", "HEAD"], text=True
        ).strip(),
        "bigredgym_worktree": subprocess.check_output(
            git + ["status", "--short"], text=True
        ),
    }


class OffscreenView:
    """Renders recorded qpos frames from a fixed side camera that follows the base."""

    def __init__(self, model, width, height):
        model.vis.global_.offwidth, model.vis.global_.offheight = width, height
        self.model = model
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.azimuth, self.camera.elevation = 125.0, -8.0
        self.camera.distance = 1.2
        self.data = mujoco.MjData(model)

    def __call__(self, qpos):
        self.data.qpos[:] = qpos
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.camera.lookat[:] = (qpos[0], qpos[1], 0.20)
        self.renderer.update_scene(self.data, camera=self.camera)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        return self.renderer.render().copy()


def encode(frames, size, fps, wav, out, ffmpeg):
    """Pipe RGB frames into ffmpeg (H.264) and mux the WAV audio track."""
    width, height = size
    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-i", str(wav),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
        "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart",
        str(out),
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")
