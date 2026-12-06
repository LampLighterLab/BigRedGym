"""Fixed-tempo synchronization evaluation for Go2Rhythm policies and IK/PD.

The beat phase is driven from a fixed schedule, as deployment would drive it,
with deterministic actions on MuJoCo CPU, flat ground, no pushes, no tempo
switches, DR off unless --dr is given, and robots that are never reset. Each
robot stands for 2 s at the 0.27 m center, ramps its amplitude over 2 s, then
squats at one frequency. The IK/PD controller converts the target height into
joint position targets without a checkpoint. With --advance_s, the controller
sees the reference that many seconds early. Metrics compare base height with the
un-advanced target h*(t) = c - A cos(phi(t)), whose bottoms (phi = 0 mod 2 pi)
are the beats: fundamental gain and lag, per-beat squat-bottom asynchrony,
phase-locking R, NRMSE, and safety margins. Writes one JSON report.
"""

import argparse
import copy
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from gym import GYM_ROOT_DIR
from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.go2.go2rhythm import GRAVITY
from gym.envs.go2.go2rhythm import Go2Rhythm
from gym.utils.helpers import get_load_path, set_seed
from gym.utils.task_registry import task_registry
from gym.utils.torch_quat import quat_rotate_inverse

PROTOCOL = "go2rhythm-fixed-tempo-v1"
PROTOCOL_V2 = "go2rhythm-fixed-tempo-v2"
CENTER, STAND_S, RAMP_S, SKIP_CYCLES = 0.27, 2.0, 2.0, 2
CONTACT_N = 5.0
B0_GAIT_HZ = 2.0
JOINTS = ("hip", "thigh", "calf")
# Synchronization and simulation safety criteria from the project proposal.
CRITERIA = {
    "gain": (0.8, 1.2),
    "abs_mean_async_ms": 50.0,
    "async_sd_ms": 30.0,
    "phase_lock_R": 0.9,
    "max_tilt_deg": 12.0,
    "min_joint_margin_rad": 0.05,
    "peak_speed_over_limit": 0.8,
    "peak_torque_over_limit": 0.8,
    "min_foot_force_over_weight": 0.3,
}


def schedule(t, freq, amp, start):
    """Beat phase [rad] and ramped amplitude [m] at time t (arrays allowed)."""
    tau = np.maximum(t - start, 0.0)
    return 2 * np.pi * freq * tau, amp * np.clip(tau / RAMP_S, 0.0, 1.0)


class StandingIkPd:
    """Level-stance IK with joint PD, target velocity and vertical load feedforward."""

    LEVELING_GAIN = 2.0
    MAX_LEVEL_CORRECTION_M = 0.10

    def __init__(self, env):
        self.env = env
        self.previous_height = None
        self.default = env.default_dof_pos.index_select(1, env.actuated_dof_indices)
        self.velocity_limit = env.dof_vel_limits.index_select(
            0, env.actuated_dof_indices
        )
        layout = env.robot_layout
        legs = [
            name.removesuffix("_thigh_joint") for name in layout.dof_groups["thighs"]
        ]
        self.hips = [env.actuated_dof_names.index(f"{leg}_hip_joint") for leg in legs]
        hip_bodies = [layout.body_names.index(f"{leg}_hip") for leg in legs]
        foot_bodies = [layout.body_names.index(f"{leg}_foot") for leg in legs]
        # The evaluator starts in the level nominal joint pose. Use its fixed
        # foot locations and nominal masses to balance weight and pitch/roll
        # moments. Link origins approximate the nominal center of mass.
        base = env.root_states[0]
        relative_pos = env._rigid_body_pos[0] - base[:3]
        body_pos = quat_rotate_inverse(
            base[3:7].expand(len(relative_pos), -1), relative_pos
        )
        foot_pos = body_pos[foot_bodies]
        mass = env._backend._nominal_link_mass.flatten()
        center_xy = (mass[:, None] * body_pos[:, :2]).sum(dim=0) / mass.sum()
        lever_xy = foot_pos[:, :2] - center_xy
        balance = torch.cat((torch.ones_like(lever_xy[:, :1]), lever_xy), dim=1).T
        wrench = body_pos.new_zeros(3)
        wrench[0] = mass.sum() * GRAVITY
        self.foot_load = torch.linalg.lstsq(balance, wrench).solution
        self.leveling_lever = lever_xy - lever_xy.mean(dim=0)
        self.hip_lever = foot_pos[:, 1] - body_pos[hip_bodies, 1]

    def set_targets(self):
        env = self.env
        low, high = env.command_ranges["base_height"]
        # Extend the low side of the body using the IMU gravity projection.
        # Centering the lever arms keeps the correction about the stance center.
        correction = self.LEVELING_GAIN * (
            env.projected_gravity[:, :2] @ self.leveling_lever.T
        )
        correction = correction.clamp(
            -self.MAX_LEVEL_CORRECTION_M, self.MAX_LEVEL_CORRECTION_M
        )
        height = env.base_height_command
        posture = env._leg_posture((height + correction).clamp(low, high))
        # LeggedRobot's PD target is a joint position offset, in radians.
        env.dof_pos_target.copy_(posture - self.default)
        if self.previous_height is None:
            env.dof_vel_target.zero_()
            self.previous_height = height.clone()
        else:
            # Differentiate the height command with the current leveling
            # correction held fixed, so IMU motion does not drive the D target.
            previous = env._leg_posture(
                (self.previous_height + correction).clamp(low, high)
            )
            velocity = (posture - previous) / env.dt
            env.dof_vel_target.copy_(
                velocity.clamp(-self.velocity_limit, self.velocity_limit)
            )
            self.previous_height.copy_(height)
        # Scale each nominal support load by (g + h'') / g for the squat.
        # Use the periodic acceleration term through the ramp and tempo
        # switch. A planted foot can only supply compressive normal force.
        accel = (
            env.squat_amp * (math.tau * env.squat_freq).square() * env.squat_phase.cos()
        )
        loads = self.foot_load * (1.0 + accel / GRAVITY).clamp_min(0.0)
        # Counter the target vertical ground reactions with -J_z.T @ F_z.
        thigh, calf = env._thigh_actuators, env._calf_actuators
        env.tau_ff.zero_()
        env.tau_ff[:, self.hips] = -loads * self.hip_lever
        env.tau_ff[:, thigh] = loads * env._nominal_foot_x
        env.tau_ff[:, calf] = (
            -loads
            * env.cfg.reward_settings.calf_length
            * (posture[:, thigh] + posture[:, calf]).sin()
        )


def set_reference(env, phase, freq, amp):
    env.commands.zero_()
    phase = torch.as_tensor(phase % math.tau, dtype=torch.float)
    amp = torch.as_tensor(amp, dtype=torch.float)
    if not isinstance(env, Go2Rhythm):
        env.base_height_command[:, 0] = CENTER - amp * phase.cos()
        return
    env.squat_phase[:, 0] = phase
    env.squat_freq[:, 0] = torch.as_tensor(freq, dtype=torch.float)
    env.squat_amp[:, 0] = amp
    env.squat_center.fill_(CENTER)
    env._update_rhythm_reference()


def set_b0_gait(env, phases):
    env.phase_frequency.fill_(B0_GAIT_HZ)
    env.phase[:, 0] = torch.as_tensor(phases, dtype=torch.float)
    env._update_phase_observation()
    env._update_gait_reference()


@torch.no_grad()
def simulate(
    env, runner, freqs, amps, seconds, advance_s, *, record_pose=False, scenario=None
):
    """Run the shared evaluation, using IK/PD when runner is None."""
    dt = env.dt
    steps = round((STAND_S + RAMP_S + seconds) / dt)
    act = env.actuated_dof_indices
    limits = env.dof_pos_limits.index_select(0, act)
    vel_lim = env.dof_vel_limits.index_select(0, act)
    tau_lim = env.actuated_torque_limits
    weight = GRAVITY * env._backend.link_mass.sum(dim=1)
    ik_pd = StandingIkPd(env) if runner is None else None
    poses = []
    previous_target = env.dof_pos_target.clone()
    rec = {
        k: []
        for k in (
            "h",
            "tilt",
            "term",
            "margin",
            "speed",
            "torque",
            "fz",
            "foot_grf_world_n",
            "feet",
            "slip",
            "target_rate_sq",
        )
    }
    for k in range(steps):
        if scenario is None:
            phase, amp = schedule(k * dt + advance_s, freqs, amps, STAND_S)
            freq = freqs
        else:
            phase, freq, amp = scenario.reference(k * dt, advance_s)
            scenario.apply_push(env, k)
        set_reference(env, phase, freq, amp)
        if ik_pd is not None:
            ik_pd.set_targets()
        else:
            actions = runner.get_inference_actions()
            runner.set_actions(runner.actor_cfg["actions"], actions)
        rate = (env.dof_pos_target - previous_target) / dt
        rec["target_rate_sq"].append(rate.square().mean(dim=1))
        previous_target.copy_(env.dof_pos_target)
        env.step()
        if record_pose:
            poses.append(np.stack([data.qpos.copy() for data in env._backend._datas]))
        q = env.dof_pos.index_select(1, act)
        grf = env.contact_forces.index_select(1, env.feet_indices)
        loads = grf[:, :, 2]
        foot_speed = env._rigid_body_lin_vel[:, env.feet_indices, :2].norm(dim=2)
        rec["h"].append(env.base_height[:, 0].clone())
        rec["tilt"].append(
            torch.rad2deg(
                torch.acos(torch.clamp(-env.projected_gravity[:, 2], -1.0, 1.0))
            )
        )
        rec["term"].append(env.terminated.clone())
        rec["margin"].append(
            torch.minimum(q - limits[:, 0], limits[:, 1] - q).view(-1, 4, 3).amin(dim=1)
        )
        rec["speed"].append(
            (env.dof_vel.index_select(1, act).abs() / vel_lim)
            .view(-1, 4, 3)
            .amax(dim=1)
        )
        rec["torque"].append((env.torques.abs() / tau_lim).view(-1, 4, 3).amax(dim=1))
        rec["fz"].append(loads.sum(dim=1) / weight)
        rec["foot_grf_world_n"].append(grf)
        rec["feet"].append((loads > CONTACT_N).sum(dim=1))
        rec["slip"].append((foot_speed * (loads > CONTACT_N)).amax(dim=1))
    trace = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}
    trace["body_weight_n"] = weight.cpu().numpy()
    if record_pose:
        trace["qpos"] = np.stack(poses)
    return trace, dt


def bottom_async(t, y, freq, beats):
    """Zero-phase band-pass [0.5f, 1.25f]; squat-bottom time minus beat time."""
    spec = np.fft.rfft(y - y.mean())
    band = np.fft.rfftfreq(len(y), t[1] - t[0])
    spec[(band < 0.5 * freq) | (band > 1.25 * freq)] = 0.0
    smooth = np.fft.irfft(spec, n=len(y))
    out = []
    for beat in beats:
        sel = (t >= beat - 0.5 / freq) & (t <= beat + 0.5 / freq)
        out.append(float(t[sel][np.argmin(smooth[sel])] - beat))
    return np.array(out)


def bottom_async_v2(t, y, freq, beats, dt):
    """Find individual minima on a locally smoothed, equally sampled trace."""
    # A centered Hann kernel spans half a period. Valid convolution uses
    # measured context on both sides and never wraps the ends of the trace.
    radius = math.ceil(0.25 / (freq * dt))
    offsets = np.arange(-radius, radius + 1) * (4 * freq * dt)
    weights = np.where(np.abs(offsets) < 1, 0.5 + 0.5 * np.cos(np.pi * offsets), 0)
    if len(y) < len(weights) + 2 or not np.isfinite(y).all():
        return np.array([])
    smooth = np.convolve(y - y.mean(), weights / weights.sum(), mode="valid")
    times = t[radius:-radius]
    out = []
    for beat in beats:
        lower, upper = beat - 0.5 / freq, beat + 0.5 / freq
        candidates = np.flatnonzero(
            (times >= lower - dt / 2) & (times <= upper + dt / 2)
        )
        if candidates.size == 0:
            continue
        k = candidates[np.argmin(smooth[candidates])]
        if not 0 < k < len(smooth) - 1:
            continue
        left, middle, right = smooth[k - 1 : k + 2]
        curvature = left - 2 * middle + right
        if curvature <= 0 or middle > min(left, right):
            continue
        minimum = times[k] + 0.5 * dt * (left - right) / curvature
        if lower <= minimum < upper:
            out.append(minimum - beat)
    return np.array(out)


def scoring_window(t, freq, protocol):
    """Return the reference beats and the matching safety sample mask."""
    start = STAND_S + RAMP_S + SKIP_CYCLES / freq
    first = math.ceil((start - STAND_S) * freq + 0.5)
    beats = STAND_S + np.arange(first, 10_000) / freq
    beats = beats[beats + 0.5 / freq <= t[-1]]
    if protocol == PROTOCOL_V2 and not len(beats):
        # Timing requires complete beat windows. Still screen safety for
        # short runs over the available post-ramp samples (or the whole run).
        win = t > STAND_S + RAMP_S
        if not win.any():
            win = np.ones_like(t, dtype=bool)
    else:
        win = t >= beats[0] - 0.5 / freq
    return beats, win


def summarize(trace, dt, i, freq, amp, protocol=PROTOCOL):
    t = (np.arange(len(trace["h"])) + 1) * dt  # state after step k
    beats, win = scoring_window(t, freq, protocol)
    v2 = protocol == PROTOCOL_V2
    w = 2 * np.pi * freq
    x = np.column_stack(
        [
            np.ones(win.sum()),
            np.cos(w * (t[win] - STAND_S)),
            np.sin(w * (t[win] - STAND_S)),
        ]
    )
    (c, a, b), *_ = np.linalg.lstsq(x, trace["h"][win, i], rcond=None)
    gain, lag = math.hypot(a, b) / amp, math.atan2(-b, -a)
    if v2:
        steady = t >= STAND_S + RAMP_S
        asyn = (
            bottom_async_v2(t[steady], trace["h"][steady, i], freq, beats, dt)
            if len(beats) >= 2 and gain >= 0.5
            else np.array([])
        )
        phase_valid = len(asyn) >= 2 and len(asyn) == len(beats)
    else:
        asyn = bottom_async(t[win], trace["h"][win, i], freq, beats)
        phase_valid = bool(gain >= 0.5)
    timing_available = not v2 or phase_valid
    r_lock = (
        float(abs(np.mean(np.exp(1j * 2 * np.pi * asyn * freq))))
        if timing_available
        else None
    )
    margin = trace["margin"][win, i].min(axis=0)
    speed = trace["speed"][win, i].max(axis=0)
    torque = trace["torque"][win, i].max(axis=0)
    m = {
        "freq_hz": freq,
        "amp_m": amp,
        "norm_accel": amp * w**2 / 9.81,
        "n_beats": len(asyn),
        "gain": gain,
        "lag_ms": 1000 * lag / w,
        "mean_async_ms": 1000 * float(asyn.mean()) if timing_available else None,
        "async_sd_ms": 1000 * float(asyn.std()) if timing_available else None,
        "phase_lock_R": r_lock,
        "nrmse": math.sqrt(max(0.0, 1 + gain**2 - 2 * gain * math.cos(lag))),
        "survived": bool(not trace["term"][:, i].any()),
        "max_tilt_deg": float(trace["tilt"][win, i].max()),
        "min_joint_margin_rad": dict(zip(JOINTS, margin.round(3).tolist())),
        "peak_speed_over_limit": dict(zip(JOINTS, speed.round(2).tolist())),
        "peak_torque_over_limit": dict(zip(JOINTS, torque.round(2).tolist())),
        "min_foot_force_over_weight": float(trace["fz"][win, i].min()),
        "frac_steps_all_feet_down": float((trace["feet"][win, i] == 4).mean()),
        "peak_loaded_foot_speed_m_s": float(trace["slip"][win, i].max()),
    }
    # Bottom timing and R are only meaningful when the robot actually squats.
    m["phase_metrics_valid"] = phase_valid
    m["sync_pass"] = bool(
        timing_available
        and CRITERIA["gain"][0] <= gain <= CRITERIA["gain"][1]
        and abs(m["mean_async_ms"]) <= CRITERIA["abs_mean_async_ms"]
        and m["async_sd_ms"] <= CRITERIA["async_sd_ms"]
        and r_lock >= CRITERIA["phase_lock_R"]
    )
    m["safety_pass"] = bool(
        m["survived"]
        and m["max_tilt_deg"] <= CRITERIA["max_tilt_deg"]
        and margin.min() >= CRITERIA["min_joint_margin_rad"]
        and speed.max() <= CRITERIA["peak_speed_over_limit"]
        and torque.max() <= CRITERIA["peak_torque_over_limit"]
        and m["min_foot_force_over_weight"] >= CRITERIA["min_foot_force_over_weight"]
    )
    if v2:
        m["n_expected_beats"] = len(beats)
        if "target_rate_sq" in trace:
            m["rms_joint_target_rate_rad_s"] = float(
                np.sqrt(trace["target_rate_sq"][win, i].mean())
            )
        m["beat_errors_ms"] = (1000 * asyn).tolist() if phase_valid else []
        if not len(beats):
            m.update(gain=None, lag_ms=None, nrmse=None)
    return m


def trial_conditions(env):
    """Record the realized reset and physics draws in simulation batch order."""
    dr = env.domain_randomizer
    parameters = {
        "root_state": env.root_states,
        "dof_pos": env.dof_pos,
        "contact_friction": dr.contact_friction,
        "link_mass_scale": dr.link_mass_scale,
        "p_gains": env.p_gains,
        "d_gains": env.d_gains,
        "p_gain_scale": dr.episode_scale("p_gains"),
        "d_gain_scale": dr.episode_scale("d_gains"),
    }
    return {
        "control_dt_s": env.dt,
        "physics_dt_s": float(env._backend._mjm.opt.timestep),
        "joint_names": list(env.robot_layout.dof_names),
        "body_names": list(env.robot_layout.body_names),
        "foot_names": [env.robot_layout.body_names[i] for i in env.feet_indices],
        "batch": {
            name: values.cpu().tolist() if values is not None else None
            for name, values in parameters.items()
        },
    }


def build_evaluation(args, num_envs):
    import gym.envs  # noqa: F401

    env_cfg, train_cfg = copy.deepcopy(
        task_registry.get_cfgs(
            args.task, original_cfg=args.load_run is not None, load_run=args.load_run
        )
    )
    env_cfg.env.num_envs = num_envs
    env_cfg.env.episode_length_s = STAND_S + RAMP_S + args.seconds + 5
    env_cfg.commands.resampling_time = env_cfg.env.episode_length_s
    if args.task != "go2height":
        env_cfg.commands.tempo_switch_prob = 0.0
    env_cfg.push_robots.toggle = False
    env_cfg.init_state.reset_mode = "reset_to_basic"
    if not args.dr:
        apply_domain_randomization_override(env_cfg, "off")
    env_cfg.seed = args.seed
    train_cfg.runner.device = "cpu"
    train_cfg.runner.resume = False
    train_cfg.logging.enable_local_saving = False
    train_cfg.log_dir = None
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    set_seed(args.seed)
    path = None
    if args.controller == "ppo":
        path = Path(
            get_load_path(
                name=train_cfg.runner.experiment_name,
                load_run=train_cfg.runner.load_run,
                checkpoint=args.checkpoint,
            )
        )
    env = task_registry.make_env(args.task, env_cfg, "cpu", True, "mujoco")
    try:
        runner = None
        if path is not None:
            runner = task_registry.make_alg_runner(env, train_cfg)
            runner.load(path, load_optimizer=False)
            runner.switch_to_eval()
    except Exception:
        env._backend.close()
        raise
    return env, runner, path, train_cfg


@contextmanager
def atomic_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        scratch = Path(stream.name)
    try:
        with scratch.open("wb") as stream:
            yield stream
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", default="go2rhythm")
    parser.add_argument("--controller", choices=("ppo", "ik-pd"), default="ppo")
    parser.add_argument(
        "--load_run",
        help="required for PPO; optional source of matched configs for IK/PD",
    )
    parser.add_argument("--checkpoint", type=int, default=-1)
    parser.add_argument("--freqs", default="0.5,0.625,0.75,0.875,1.0,1.25,1.5,1.75,2.0")
    parser.add_argument("--amps", default="0.02,0.04")
    parser.add_argument("--seconds", type=float, default=16.0)
    parser.add_argument("--advance_s", type=float, default=0.0)
    parser.add_argument("--dr", action="store_true", help="keep the config's DR")
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--protocol",
        choices=("v1", "v2", "both"),
        default="v1",
        help="both scores the same rollout and appends .v1/.v2 to the output stem",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--trace", type=Path, help="save the rollout for offline scoring"
    )
    parser.add_argument(
        "--record-pose", action="store_true", help="include qpos in trace"
    )
    parser.add_argument(
        "--rescore", type=Path, help="score an existing rollout archive"
    )
    args = parser.parse_args()
    if args.rescore is not None:
        if args.output is None:
            parser.error("--rescore requires --output")
        with np.load(args.rescore, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            trace = {k: data[k] for k in data.files if k not in ("metadata", "qpos")}
        write_scores(metadata, trace, args.protocol, args.output)
        return
    if args.controller == "ppo" and args.load_run is None:
        parser.error("--load_run is required for PPO")
    if args.controller == "ik-pd" and args.checkpoint != -1:
        parser.error("--checkpoint is only used by PPO")
    if args.controller == "ik-pd" and args.task == "go2height":
        parser.error("IK/PD requires a rhythm task")
    if args.record_pose and args.trace is None:
        parser.error("--record-pose requires --trace")

    freqs = [float(f) for f in args.freqs.split(",")]
    amps = [float(a) for a in args.amps.split(",")]
    cells = [(f, a) for f in freqs for a in amps for _ in range(args.replicas)]
    env, runner, path, train_cfg = build_evaluation(args, len(cells))
    try:
        conditions = trial_conditions(env)
        if args.task == "go2height":
            rng = np.random.default_rng(args.seed)
            if args.dr:
                phases = rng.uniform(0, math.tau, len(cells))
            else:
                phases = np.tile(
                    np.arange(args.replicas) * math.tau / args.replicas,
                    len(cells) // args.replicas,
                )
            set_b0_gait(env, phases)
            conditions["b0_gait"] = {
                "frequency_hz": B0_GAIT_HZ,
                "phase_rad": phases.tolist(),
            }
        cell_f = np.array([c[0] for c in cells])
        cell_a = np.array([c[1] for c in cells])
        trace, dt = simulate(
            env,
            runner,
            cell_f,
            cell_a,
            args.seconds,
            args.advance_s,
            record_pose=args.record_pose,
        )
        trained = [] if args.task == "go2height" else env.cfg.commands.squat_freqs
    finally:
        env._backend.close()

    report_dir = Path(GYM_ROOT_DIR, "logs", f"{train_cfg.runner.experiment_name}_eval")
    if path is None:
        report_dir /= "ik-pd"
        if args.load_run is not None:
            report_dir /= train_cfg.runner.load_run
        suffix = ""
    else:
        report_dir /= path.parent.name
        suffix = f"_{path.stem}"
    report = {
        "task": args.task,
        "controller": args.controller,
        "config_source": (
            train_cfg._original_cfg_source_dir if args.load_run is not None else None
        ),
        "checkpoint": str(path.resolve()) if path is not None else None,
        "checkpoint_sha256": (
            hashlib.sha256(path.read_bytes()).hexdigest() if path is not None else None
        ),
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "worktree": subprocess.check_output(["git", "status", "--short"], text=True),
    }
    report.update(
        arguments={
            k: v
            for k, v in vars(args).items()
            if k not in {"protocol", "output", "trace", "record_pose", "rescore"}
        },
        dt=dt,
        cells=cells,
        trained=list(trained),
        conditions=conditions,
    )
    if args.trace is not None:
        with atomic_output(args.trace) as archive:
            np.savez_compressed(archive, metadata=json.dumps(report), **trace)
    write_scores(report, trace, args.protocol, args.output, report_dir, suffix)


def write_scores(metadata, trace, scoring, output_path, report_dir=None, suffix=""):
    arguments, dt, cells, trained, conditions = (
        metadata[k] for k in ("arguments", "dt", "cells", "trained", "conditions")
    )
    report = {
        k: v
        for k, v in metadata.items()
        if k not in {"arguments", "dt", "cells", "trained", "conditions"}
    }
    protocols = {"v1": PROTOCOL, "v2": PROTOCOL_V2}
    versions = protocols if scoring == "both" else (scoring,)
    for version in versions:
        protocol = protocols[version]
        output = output_path or report_dir / f"{protocol}{suffix}.json"
        if output_path is not None and scoring == "both":
            output = output.with_name(f"{output.stem}.{version}{output.suffix}")
        results = [
            summarize(trace, dt, i, f, a, protocol) for i, (f, a) in enumerate(cells)
        ]
        for i, m in enumerate(results):
            m["trained_freq"] = m["freq_hz"] in trained
            if version == "v2":
                m["replica"] = i % arguments["replicas"]
        scored = (
            {"protocol": protocol}
            | report
            | {
                "arguments": arguments | {"output": str(output)},
                "criteria": CRITERIA,
                "results": results,
            }
        )
        if version == "v2":
            scored["trial_conditions"] = conditions
        with atomic_output(output) as stream:
            stream.write((json.dumps(scored, indent=1) + "\n").encode("utf-8"))
        if scoring != "v1":
            print(protocol)
        for m in results:
            timing = (
                f"{m['mean_async_ms']:+6.0f}±{m['async_sd_ms']:3.0f} ms "
                f"R={m['phase_lock_R']:.2f}"
                if m["mean_async_ms"] is not None
                else "unavailable"
            )
            gain = f"{m['gain']:.2f}" if m["gain"] is not None else "unavailable"
            print(
                f"f={m['freq_hz']:5.3f} A={m['amp_m']:.2f} "
                f"trained={m['trained_freq']!s:5} gain={gain} "
                f"async={timing} sync={m['sync_pass']!s:5} "
                f"safe={m['safety_pass']!s:5} tilt={m['max_tilt_deg']:4.1f} "
                f"4feet={m['frac_steps_all_feet_down']:.2f} "
                f"minFz/W={m['min_foot_force_over_weight']:.2f}"
            )
        print(json.dumps({"output": str(output)}))


if __name__ == "__main__":
    main()
