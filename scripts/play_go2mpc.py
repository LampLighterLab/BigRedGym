"""Run the Phase 2 straight-line waypoint prototype with a saved Go2Osc actor."""

import argparse
import math
from collections import Counter
from pathlib import Path

import mujoco
import torch

from gym.envs.go2.phase2.kinematics import foot_positions
from gym.envs.go2.phase2.mpc_controller import OscillatorMPC
from gym.envs.go2.phase2.proprio_velocity import ProprioVelocity, velocity_features
from gym.utils.torch_quat import quat_apply
from gym.utils.helpers import set_seed
from gym.utils.original_cfg import original_task_from_run
from gym.utils.task_registry import select_backend, task_registry
from scripts.play import get_play_args, setup


def setup_mpc(args):
    if not args.original_cfg:
        return setup(args)

    from gym import GYM_ROOT_DIR
    import gym.envs  # noqa: F401

    env_cfg, train_cfg = task_registry.get_cfgs(
        args.task,
        original_cfg=True,
        experiment_name=args.experiment_name,
        load_run=args.load_run,
    )
    experiment = train_cfg.runner.experiment_name
    run = train_cfg.runner.load_run
    backend = select_backend(env_cfg, args.device, args.backend)
    with original_task_from_run(
        args.task, Path(GYM_ROOT_DIR) / "logs" / experiment / run
    ) as (task_class, env_cfg, train_cfg):
        env_cfg.env.num_envs = args.num_envs
        env_cfg.env.episode_length_s = 50
        env_cfg.commands.resampling_time = 9999
        env_cfg.push_robots.toggle = False
        env_cfg.init_state.reset_mode = "reset_to_basic"
        if hasattr(env_cfg, "viewer"):
            env_cfg.viewer.show_ui = args.viewer_ui
        env_cfg.seed = train_cfg.seed = set_seed(
            args.seed if args.seed is not None else -1
        )
        train_cfg.runner.device = args.device
        train_cfg.runner.resume = True
        train_cfg.runner.experiment_name = experiment
        train_cfg.runner.load_run = run
        train_cfg.runner.checkpoint = args.checkpoint
        train_cfg.logging.enable_local_saving = False
        task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
        task_registry.set_log_dir_name(train_cfg)
        env_cfg.seed = set_seed(env_cfg.seed)
        env = task_class(
            cfg=env_cfg, device=args.device, headless=args.headless, backend=backend
        )
        runner = task_registry.make_alg_runner(env, train_cfg)
        runner.switch_to_eval()
    return env, runner


def track_floor_contacts(env, *, reached_treads=None, tread_support=None):
    data = env._backend._datas[0]
    model = data.model
    floor = {
        index
        for index, kind in enumerate(model.geom_type)
        if kind == mujoco.mjtGeom.mjGEOM_PLANE
        or model.geom(index).name.startswith("playback_stair_")
    }
    monitored = {}
    foot_names = {}
    treads = {}
    for geom, body_id in enumerate(model.geom_bodyid):
        name = model.body(body_id).name
        if name and body_id != 0 and not name.endswith("_foot"):
            monitored[geom] = name
        if reached_treads is not None and name.endswith("_foot"):
            foot_names[geom] = name
        geom_name = model.geom(geom).name
        if reached_treads is not None and geom_name.startswith("playback_stair_"):
            treads[geom] = int(geom_name.rsplit("_", 1)[1])
    contacts = Counter()
    update = env._post_physics_step

    def sample():
        update()
        bodies = set()
        feet_on_treads = {}
        for contact in data.contact:
            first, second = contact.geom
            if second in floor:
                first, second = second, first
            if first in floor and second in monitored:
                bodies.add(monitored[second])
            if first in treads and second in foot_names:
                # The normal points from contact.geom[0] toward contact.geom[1].
                vertical_normal = contact.frame[2]
                if first != contact.geom[0]:
                    vertical_normal = -vertical_normal
                if vertical_normal > 0.7 and contact.efc_address >= 0:
                    foot = foot_names[second]
                    reached_treads[foot] = max(
                        reached_treads.get(foot, 0), treads[first]
                    )
                    feet_on_treads[foot] = max(
                        feet_on_treads.get(foot, 0), treads[first]
                    )
        contacts.update(bodies)
        if tread_support is not None and len(feet_on_treads) == 4:
            levels = set(feet_on_treads.values())
            if len(levels) == 1:
                tread_support.update(levels)

    env._post_physics_step = sample
    return contacts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waypoint", type=float, required=True, help="Distance in m")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument(
        "--stair-rise",
        type=float,
        help="Add three physical steps with this riser height in meters.",
    )
    parser.add_argument("--stair-swing-weight", type=float, default=0.0)
    parser.add_argument(
        "--max-forward-speed",
        type=float,
        help="Cap the forward speed request within the saved policy's range (m/s).",
    )
    parser.add_argument(
        "--straight-only",
        action="store_true",
        help="Retained for existing commands. All runs are straight-line.",
    )
    parser.add_argument(
        "--mpc-lateral-weight",
        type=float,
        default=0.0,
        help="Weight lateral velocity tracking in the geometry predictor (simulation).",
    )
    parser.add_argument(
        "--ablate-measured-grf",
        action="store_true",
        help="Use zero measured GRF in the actor observation as a simulation probe.",
    )
    parser.add_argument(
        "--velocity-estimator",
        type=Path,
        help="Simulation-trained TorchScript model for proprioceptive planar velocity.",
    )
    parser.add_argument(
        "--estimated-position",
        action="store_true",
        help="Use integrated estimated velocity for waypoint guidance in simulation.",
    )
    options, playback_args = parser.parse_known_args()
    if not all(math.isfinite(x) and x > 0 for x in (options.waypoint, options.seconds)):
        parser.error("waypoint and seconds must be positive and finite")

    if options.estimated_position and options.velocity_estimator is None:
        parser.error("--estimated-position requires --velocity-estimator")
    args = get_play_args(playback_args)
    if args.task not in ("go2osc", "go2osc_phase2") or (
        args.backend, args.device, args.num_envs
    ) != ("mujoco", "cpu", 1):
        parser.error(
            "use --task go2osc or go2osc_phase2 with "
            "--backend mujoco --device cpu --num_envs 1"
        )
    staircase = None
    if options.stair_rise is not None:
        if not math.isfinite(options.stair_rise) or options.stair_rise <= 0:
            parser.error("--stair-rise must be positive and finite")
        staircase = (0.75, 0.35, options.stair_rise, 3)
    if (
        not math.isfinite(options.stair_swing_weight)
        or options.stair_swing_weight < 0
        or (options.stair_swing_weight > 0 and staircase is None)
    ):
        parser.error(
            "--stair-swing-weight requires stairs and a finite nonnegative weight"
        )
    if staircase is not None:
        parser.error("Stair playback requires the dev branch's staircase backend")
    env, runner = setup_mpc(args)
    reached_treads = {} if staircase is not None else None
    tread_support = Counter() if staircase is not None else None
    contacts = track_floor_contacts(
        env, reached_treads=reached_treads, tread_support=tread_support
    )
    estimator = (
        ProprioVelocity(options.velocity_estimator)
        if options.velocity_estimator is not None
        else None
    )
    controller = OscillatorMPC(env.dt, lateral_weight=options.mpc_lateral_weight)
    start_xy = env.root_states[0, :2].clone()
    estimated_xy = start_xy.clone()
    estimation_error = torch.zeros(2)
    goal_xy = start_xy + torch.tensor([options.waypoint, 0.0])
    lower, upper = env.cfg.commands.ranges.lin_vel_x
    if options.max_forward_speed is not None:
        cap = options.max_forward_speed
        if not math.isfinite(cap) or not max(0.22, lower) <= cap <= upper:
            parser.error(
                "forward speed cap must be within the saved walking command range"
            )
        upper = cap
    n_steps = max(1, round(options.seconds / env.dt))
    hold_offset = None
    hold_step = 0
    settled_steps = 0
    blend_steps = max(1, round(0.20 / env.dt))
    tracking_squared_error = 0.0
    measured_forward_sum = 0.0
    requested_forward_sum = 0.0
    force_squared_error = 0.0
    for index in range(n_steps):
        estimated_world_velocity = None
        if estimator is not None:
            feature_row = velocity_features(
                env.dof_pos_obs[0],
                env.dof_vel[0],
                env.base_ang_vel[0],
                env.projected_gravity[0],
            )
            estimated_body_xy = estimator.update(feature_row)
            estimated_body = torch.cat(
                (estimated_body_xy, estimated_body_xy.new_zeros(1))
            )
            estimated_world_velocity = quat_apply(env.base_quat[0], estimated_body)[:2]
            estimation_error += (estimated_body_xy - env.base_lin_vel[0, :2]).square()
            if index:
                estimated_xy += estimated_world_velocity * env.dt
        estimate_for_guidance = (
            estimated_xy if options.estimated_position else env.root_states[0, :2]
        )
        displacement = goal_xy - estimate_for_guidance
        remaining = displacement[0].item()
        reached = remaining <= 0
        env.commands[0, 1:3] = 0.0
        if hold_offset is None and reached:
            hold_offset = env.dof_pos_target.clone()
            walking_damping = env.d_gains.clone()
        if hold_offset is not None:
            hold_step += 1
            fraction = max(0.0, 1.0 - hold_step / blend_steps)
            env.dof_pos_target.copy_(hold_offset * fraction)
            env.d_gains.copy_(fraction * walking_damping + (1.0 - fraction) * 2.0)
            env.step()
            position_error = (env.root_states[0, :2] - goal_xy).norm().item()
            planar_speed = env.root_states[0, 7:9].norm().item()
            if position_error <= 0.10 and planar_speed <= 0.05:
                settled_steps += 1
            else:
                settled_steps = 0
            if env.terminated.item():
                break
            env.check_exit()
            continue

        speed_ref = min(upper, max(0.0, remaining))
        # Stay within the saved actor's training command range.
        speed_ref = max(lower, speed_ref)
        env.commands[0, 0] = speed_ref
        qx, qy, qz, qw = env.base_quat[0].tolist()
        heading = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
        cosine, sine = math.cos(heading), math.sin(heading)
        heading_frame = torch.tensor([[cosine, -sine], [sine, cosine]])
        feet_relative = quat_apply(
            env.base_quat.repeat(4, 1), foot_positions(env.dof_pos[0])
        )
        stair_approach = None
        if options.stair_swing_weight > 0:
            start, tread, rise, count = staircase
            feet_world = feet_relative + env.root_states[0, :3]
            edges = start + tread * torch.arange(count)
            distances = edges[:, None] - feet_world[:, 0]
            near_edge = ((distances >= 0) & (distances < 0.15)).any(dim=0)
            within_width = feet_world[:, 1].abs() < 0.48
            stair_approach = (
                options.stair_swing_weight * rise * (near_edge & within_width).float()
            )
        feet_relative[:, :2] = feet_relative[:, :2] @ heading_frame
        world_velocity = (
            estimated_world_velocity
            if estimated_world_velocity is not None
            else env.root_states[0, 7:9]
        )
        velocity = world_velocity @ heading_frame
        lateral_ref = max(-0.15, min(0.15, 0.5 * displacement[1].item()))
        velocity_ref = torch.tensor([speed_ref, lateral_ref])
        phase = env.phase[0].clone()
        rate, amplitude = controller.plan_from_geometry(
            phase,
            env.cfg.osc.omega,
            feet_relative,
            velocity,
            velocity_ref,
            stair_approach=stair_approach,
        )
        native_references = hasattr(env, "osc_rate")
        if native_references:
            env.osc_rate[0] = rate
            env.osc_peak[0] = amplitude
            env.osc_feedback[0].zero_()
        env.phase_frequency[0] = rate
        env.target_grf[0] = amplitude * (-phase.sin()).clamp_min(0)
        if options.ablate_measured_grf:
            env.measured_grf[0].zero_()
        actions = runner.get_inference_actions()
        if not torch.isfinite(actions).all():
            raise RuntimeError("Policy returned nonfinite actions")
        runner.set_actions(
            runner.actor_cfg["actions"], actions, runner.actor_cfg["disable_actions"]
        )
        env.step()
        if not native_references:
            phase, force_reference = controller.advance(phase, rate, amplitude)
            env.phase[0] = phase
            env.phase_obs[0] = torch.cat((phase.sin(), phase.cos()))
            env.target_grf[0] = force_reference
        measured_forward = (env.root_states[0, 7:9] @ heading_frame[:, 0]).item()
        measured_forward_sum += measured_forward
        requested_forward_sum += speed_ref
        tracking_squared_error += (measured_forward - speed_ref) ** 2
        force_squared_error += (
            (env.measured_grf[0] - env.target_grf[0]).square().mean().item()
        )
        if env.terminated.item():
            break
        env.check_exit()

    steps = index + 1
    position = (env.root_states[0, :2] - start_xy).tolist()
    speed = env.root_states[0, 7:9].norm().item()
    arrived = settled_steps >= math.ceil(0.5 / env.dt) and not env.terminated.item()
    print(
        f"Steps: {steps}; position: ({position[0]:.3f}, {position[1]:.3f}) m; "
        f"final planar speed: {speed:.3f} m/s"
    )
    locomotion_steps = max(1, steps - hold_step)
    speed_rmse = math.sqrt(tracking_squared_error / locomotion_steps)
    print(
        "Forward velocity mean actual/target: "
        f"{measured_forward_sum / locomotion_steps:.3f}/"
        f"{requested_forward_sum / locomotion_steps:.3f} m/s; "
        f"RMSE: {speed_rmse:.3f} m/s; stand-hold steps: {hold_step}"
    )
    force_rmse = math.sqrt(force_squared_error / locomotion_steps)
    print(f"Vertical force RMSE: {force_rmse:.3f} body weights")
    print(
        f"Non-foot floor contacts by physics substep: {dict(sorted(contacts.items()))}"
    )
    if reached_treads is not None:
        highest = {
            foot: reached_treads.get(foot, 0)
            for foot in env.robot_layout.body_groups["feet"]
        }
        print(f"Highest tread contacted from above by foot (0 = none): {highest}")
        print(
            "Four-foot support substeps by tread: "
            f"{dict(sorted(tread_support.items()))}"
        )
    if estimator is not None:
        rmse = (estimation_error / steps).sqrt().tolist()
        odometry_error = (estimated_xy - env.root_states[0, :2]).norm().item()
        print(
            f"Estimated body vx/vy RMSE: {rmse[0]:.3f}/{rmse[1]:.3f} m/s; "
            f"final odometry error: {odometry_error:.3f} m"
        )
    print(f"Settled at waypoint: {arrived}; terminated: {env.terminated.item()}")


if __name__ == "__main__":
    main()
