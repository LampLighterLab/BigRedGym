"""Run the Phase 2 straight-line waypoint prototype with a saved Go2Osc actor."""

import argparse
import math

import torch

from gym.envs.go2.go2_oscillators import phase_rate
from gym.envs.go2.phase2.mpc_controller import OscillatorMPC
from gym.utils.torch_quat import quat_rotate_inverse
from scripts.play import get_play_args, setup


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waypoint", type=float, required=True, help="Distance in m")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument(
        "--straight-only",
        action="store_true",
        help="Keep yaw commands at zero and stop at the forward waypoint coordinate.",
    )
    options, playback_args = parser.parse_known_args()
    if not all(math.isfinite(x) and x > 0 for x in (options.waypoint, options.seconds)):
        parser.error("waypoint and seconds must be positive and finite")

    args = get_play_args(playback_args)
    if (args.task, args.backend, args.device, args.num_envs) != (
        "go2osc",
        "mujoco",
        "cpu",
        1,
    ):
        parser.error("use --task go2osc --backend mujoco --device cpu --num_envs 1")
    env, runner = setup(args)
    controller = OscillatorMPC(env.dt)
    start_xy = env.root_states[0, :2].clone()
    goal_xy = start_xy + torch.tensor([options.waypoint, 0.0])
    lower, upper = env.cfg.commands.ranges.lin_vel_x
    yaw_limit = 0.0 if options.straight_only else env.cfg.commands.ranges.yaw_vel
    body_weight = float(9.81 * env._backend.link_mass.sum())
    n_steps = max(1, round(options.seconds / env.dt))
    hold_offset = None
    hold_step = 0
    settled_steps = 0
    blend_steps = max(1, round(0.20 / env.dt))
    tracking_squared_error = 0.0
    force_squared_error = 0.0
    for index in range(n_steps):
        displacement = goal_xy - env.root_states[0, :2]
        remaining = displacement[0].item()
        distance = displacement.norm().item()
        reached = distance <= 0.075 if yaw_limit > 0 else remaining <= 0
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
        env.commands[0, 2] = 0.0
        if yaw_limit > 0:
            target_direction = torch.cat((displacement, displacement.new_zeros(1)))
            direction_body = quat_rotate_inverse(
                env.base_quat, target_direction.unsqueeze(0)
            )[0]
            heading_error = math.atan2(direction_body[1], direction_body[0])
            yaw_ref = max(-yaw_limit, min(yaw_limit, 2 * heading_error))
            env.commands[0, 2] = yaw_ref if abs(yaw_ref) >= 0.07 else 0.0
            if abs(heading_error) > math.pi / 3:
                speed_ref = 0.0
            else:
                # Training snaps forward commands at or below 0.20 m/s to zero.
                speed_ref = min(upper, max(0.22, distance * math.cos(heading_error)))
        # Stay within the saved actor's training command range.
        env.commands[0, 0] = max(lower, speed_ref)
        world_forces = env.contact_forces[0, env.feet_indices]
        body_forces = quat_rotate_inverse(env.base_quat.repeat(4, 1), world_forces)
        body_forces[:, 2] = world_forces[:, 2]
        phase = env.phase[0].clone()
        osc = env.cfg.osc
        nominal_rate = phase_rate(
            phase, env.measured_grf[0].clamp(max=1), osc.omega, osc.sigma, osc.xi
        ) / (2 * math.pi)
        rate, amplitude = controller.plan(
            phase,
            nominal_rate,
            body_forces,
            body_weight,
            env.base_lin_vel[0, 0],
            speed_ref,
        )
        env.phase_frequency[0] = rate
        env.target_grf[0] = amplitude * (-phase.sin()).clamp_min(0)
        actions = runner.get_inference_actions()
        if not torch.isfinite(actions).all():
            raise RuntimeError("Policy returned nonfinite actions")
        runner.set_actions(
            runner.actor_cfg["actions"], actions, runner.actor_cfg["disable_actions"]
        )
        env.step()
        phase, force_reference = controller.advance(phase, rate, amplitude)
        env.phase[0] = phase
        env.phase_obs[0] = torch.cat((phase.sin(), phase.cos()))
        env.target_grf[0] = force_reference
        tracking_squared_error += (env.base_lin_vel[0, 0].item() - speed_ref) ** 2
        force_squared_error += (
            (env.measured_grf[0] - force_reference).square().mean().item()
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
    print(f"Walking velocity RMSE: {speed_rmse:.3f} m/s; stand-hold steps: {hold_step}")
    force_rmse = math.sqrt(force_squared_error / locomotion_steps)
    print(f"Vertical force RMSE: {force_rmse:.3f} body weights")
    print(f"Settled at waypoint: {arrived}; terminated: {env.terminated.item()}")


if __name__ == "__main__":
    main()
