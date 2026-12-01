"""Evaluate a gait-conditioned Go2 policy over a grid of fixed commands.

Every scenario holds one gait, stepping frequency, forward speed, body height
and footswing height for the whole run (no resampling, no resets). After a
settle period the script records, for each environment:

* contact-schedule agreement: fraction of foot-steps where the measured
  contact (vertical foot force above ``--contact_force`` N) matches the
  schedule, counting only steps where the schedule is clearly stance or
  swing (|desired - 0.5| > 0.3);
* forward-velocity error, mechanical power sum(max(tau * qdot, 0)) and cost
  of transport P / (m g |v|);
* body-height error and mid-swing foot-height error;
* readiness quantities: fraction of joint targets clipped at the joint
  limits, peak |torque| / limit, and the share of action energy above
  ``--hf_cutoff`` Hz;
* fraction of steps with any calf body touching the ground (kneeling);
* survival with one fixed criterion for every model: net contact force above
  1 N on base/Head/thigh bodies, or tilt above 30 degrees.

Environments that fail are excluded from the other metrics.

``--readiness`` turns on domain randomization (friction 0.4-1.0, link mass
+-15 %, PD gains +-20 %) and a push every 5 s. ``--kp/--kd`` override the PD
gains (the deploy defaults are 30/2) and ``--delay`` holds each action back
by that many control steps.

Usage:
    uv run --frozen scripts/eval_gait.py --task go2gait \
        --experiment_name go2gait --load_run <run> --checkpoint 1500
"""

import argparse
import json
import math
from pathlib import Path

import torch

import gym.envs  # noqa: F401
from gym import GYM_ROOT_DIR
from gym.envs.go2.go2gait import GAIT_OFFSETS
from gym.utils.helpers import set_seed
from gym.utils.task_registry import task_registry

FORBIDDEN_BODIES = ["base", "Head", "thigh"]
TILT_LIMIT_DEG = 30.0


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", required=True)
    p.add_argument("--experiment_name", required=True)
    p.add_argument("--load_run", required=True)
    p.add_argument("--checkpoint", type=int, required=True)
    p.add_argument("--num_envs", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--gaits", nargs="+", default=["trot"])
    p.add_argument("--vx", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5])
    p.add_argument("--frequency", type=float, nargs="+", default=[2.0])
    p.add_argument("--height", type=float, default=0.28)
    p.add_argument("--footswing", type=float, default=0.08)
    p.add_argument("--settle", type=float, default=2.0, help="s")
    p.add_argument("--duration", type=float, default=6.0, help="s measured")
    p.add_argument("--contact_force", type=float, default=5.0, help="N")
    p.add_argument("--hf_cutoff", type=float, default=5.0, help="Hz")
    p.add_argument("--readiness", action="store_true")
    p.add_argument("--kp", type=float, default=None)
    p.add_argument("--kd", type=float, default=None)
    p.add_argument("--delay", type=int, default=0, help="control steps")
    p.add_argument(
        "--latency",
        type=int,
        default=None,
        help="fixed env action latency in control steps, for tasks with "
        "control.action_latency_steps_range (default: as trained)",
    )
    p.add_argument("--tag", default="", help="suffix for the output file")
    return p.parse_args(argv)


def setup(args, seed):
    env_cfg, train_cfg = task_registry.get_cfgs(
        args.task,
        original_cfg=True,
        experiment_name=args.experiment_name,
        load_run=args.load_run,
    )
    env_cfg.env.num_envs = args.num_envs
    env_cfg.env.episode_length_s = 1000
    env_cfg.commands.resampling_time = 1e9
    env_cfg.commands.resample_base_height = False
    env_cfg.init_state.reset_mode = "reset_to_basic"
    dr = env_cfg.domain_randomization
    if args.readiness:
        dr.startup.contact_friction_range = [0.4, 1.0]
        dr.startup.link_mass_scale_range = [0.85, 1.15]
        dr.episode.scale_ranges = {"p_gains": [0.8, 1.2], "d_gains": [0.8, 1.2]}
        env_cfg.push_robots.toggle = True
        env_cfg.push_robots.interval_s = 5
    else:
        dr.startup.contact_friction_range = None
        dr.startup.link_mass_scale_range = None
        dr.episode.scale_ranges = {}
        env_cfg.push_robots.toggle = False
    if args.kp is not None:
        env_cfg.control.stiffness = {k: args.kp for k in env_cfg.control.stiffness}
    if args.kd is not None:
        env_cfg.control.damping = {k: args.kd for k in env_cfg.control.damping}
    # Evaluate with the full action smoothing, as deployed (no curriculum).
    if getattr(env_cfg.control, "ema_curriculum_steps", None) is not None:
        env_cfg.control.ema_curriculum_steps = None
    if args.latency is not None:
        env_cfg.control.action_latency_steps_range = [args.latency, args.latency]
    env_cfg.seed = train_cfg.seed = seed

    train_cfg.runner.device = "cpu"
    train_cfg.runner.resume = True
    train_cfg.runner.checkpoint = args.checkpoint
    train_cfg.logging.enable_local_saving = False
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    task_registry.set_log_dir_name(train_cfg)
    set_seed(seed)
    env = task_registry.make_env(
        args.task, env_cfg, device="cpu", headless=True, backend="mujoco"
    )
    runner = task_registry.make_alg_runner(env, train_cfg)
    runner.switch_to_eval()
    return env, runner, train_cfg


def apply_commands(env, gait, frequency, vx, height, footswing):
    env.commands[:] = torch.tensor([vx, 0.0, 0.0])
    if hasattr(env, "gait_offsets"):
        env.gait_offsets[:] = torch.tensor(GAIT_OFFSETS[gait])
        env.footswing_height_command[:] = footswing
    env.phase_frequency[:] = frequency
    env.base_height_command[:] = height
    if hasattr(env, "_update_foot_phases"):
        env._update_foot_phases()


def high_frequency_share(actions, dt, cutoff):
    """Share of action energy above cutoff, per env: actions is [T, N, J]."""
    detrended = actions - actions.mean(dim=0, keepdim=True)
    power = torch.fft.rfft(detrended, dim=0).abs().square()
    freqs = torch.fft.rfftfreq(actions.shape[0], d=dt)
    total = power.sum(dim=(0, 2))
    high = power[freqs > cutoff].sum(dim=(0, 2))
    return high / total.clamp(min=1e-12)


def run_scenario(env, runner, args, scenario, seed):
    set_seed(seed)
    env.timed_out[:] = True
    env.reset()
    apply_commands(env, **scenario)
    forbidden = env._backend.build_contact_indices(FORBIDDEN_BODIES, "cpu")
    calves = env._backend.build_contact_indices(["calf"], "cpu")
    tilt_limit = math.radians(TILT_LIMIT_DEG)
    scale = env.scales["dof_pos_target"]
    limits = env.dof_pos_limits.index_select(0, env.actuated_dof_indices)
    torque_limits = env.actuated_torque_limits
    settle = round(args.settle / env.dt)
    steps = settle + round(args.duration / env.dt)
    queue = []
    failed = torch.zeros(env.num_envs, dtype=torch.bool)
    keys = ("agree", "vx", "power", "height", "swing", "clip", "calf")
    log = {k: [] for k in keys}
    log.update(peak_torque=torch.zeros(env.num_envs), actions=[])
    has_schedule = hasattr(env, "desired_contact")
    for k in range(steps):
        queue.append(runner.get_inference_actions())
        action = queue.pop(0) if len(queue) > args.delay else torch.zeros_like(queue[0])
        reference = env.gait_reference + env.default_dof_pos.index_select(
            1, env.actuated_dof_indices
        )
        raw = action * scale
        clipped = (raw < limits[:, 0] - reference) | (raw > limits[:, 1] - reference)
        runner.set_actions(runner.actor_cfg["actions"], action, False)
        env.step()

        g = env.projected_gravity
        tilt = torch.atan2(g[:, :2].norm(dim=1), -g[:, 2])
        contact = env.contact_forces[:, forbidden].norm(dim=-1) > 1.0
        failed |= contact.any(dim=1) | (tilt > tilt_limit)
        if k < settle:
            continue
        log["actions"].append(action.clone())
        log["clip"].append(clipped.float().mean(dim=1))
        calf_force = env.contact_forces[:, calves].norm(dim=-1)
        log["calf"].append((calf_force > 1.0).any(dim=1).float())
        log["vx"].append(env.base_lin_vel[:, 0].clone())
        vel = env.dof_vel.index_select(1, env.actuated_dof_indices)
        log["power"].append(torch.clamp(env.torques * vel, min=0.0).sum(dim=1))
        log["peak_torque"] = torch.maximum(
            log["peak_torque"], (env.torques.abs() / torque_limits).amax(dim=1)
        )
        log["height"].append(env.base_height[:, 0].clone())
        if has_schedule:
            measured = env.contact_forces[:, env.feet_indices, 2] > args.contact_force
            desired = env.desired_contact
            clear = (desired - 0.5).abs() > 0.3
            match = (measured == (desired > 0.5)) & clear
            log["agree"].append(
                torch.stack((match.sum(dim=1), clear.sum(dim=1)), dim=1).float()
            )
            mid = (env.foot_phase > 0.7) & (env.foot_phase < 0.8)
            lift = env._foot_height() - env.cfg.reward_settings.foot_radius
            err = (lift - env.footswing_height_command).where(mid, float("nan"))
            log["swing"].append(err)

    ok = ~failed
    mass = env._backend.link_mass.sum(dim=1)
    vx = torch.stack(log["vx"]).mean(dim=0)
    power = torch.stack(log["power"]).mean(dim=0)
    result = {
        "seed": seed,
        **scenario,
        "envs": env.num_envs,
        "survived": int(ok.sum()),
    }
    if ok.any():
        result.update(
            vx_mean=vx[ok].mean().item(),
            vx_error=(vx[ok] - scenario["vx"]).abs().mean().item(),
            power_w=power[ok].mean().item(),
            cot=(power[ok] / (mass[ok] * 9.81 * vx[ok].abs().clamp(min=0.1)))
            .mean()
            .item(),
            height_error=(
                torch.stack(log["height"]).mean(dim=0)[ok] - scenario["height"]
            )
            .mean()
            .item(),
            clipped_targets=torch.stack(log["clip"]).mean(dim=0)[ok].mean().item(),
            calf_contact=torch.stack(log["calf"]).mean(dim=0)[ok].mean().item(),
            peak_torque_ratio=log["peak_torque"][ok].max().item(),
            hf_action_share=high_frequency_share(
                torch.stack(log["actions"]), env.dt, args.hf_cutoff
            )[ok]
            .mean()
            .item(),
        )
        if has_schedule:
            agree = torch.stack(log["agree"]).sum(dim=0)[ok]
            result["contact_agreement"] = (agree[:, 0].sum() / agree[:, 1].sum()).item()
            swing = torch.stack(log["swing"])[:, ok]
            result["footswing_error"] = swing.nanmean().item()
    return result


def main():
    args = get_args()
    results = []
    for seed in args.seeds:
        with torch.no_grad():
            env, runner, train_cfg = setup(args, seed)
            for gait in args.gaits:
                for frequency in args.frequency:
                    for vx in args.vx:
                        scenario = dict(
                            gait=gait,
                            frequency=frequency,
                            vx=vx,
                            height=args.height,
                            footswing=args.footswing,
                        )
                        result = run_scenario(env, runner, args, scenario, seed)
                        results.append(result)
                        print(json.dumps(result))
        env._backend.close()

    run_dir = Path(GYM_ROOT_DIR) / "logs" / args.experiment_name / args.load_run
    tag = f"_{args.tag}" if args.tag else ""
    path = run_dir / f"eval_gait_model{args.checkpoint}{tag}.json"
    path.write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
