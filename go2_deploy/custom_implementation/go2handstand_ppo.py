"""Deploy the actor produced by the registered Go2 handstand PPO task."""

import math
from pathlib import Path

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig
from go2_deploy.utility import deploy_utility
from go2_deploy.utility.go2_pitch_geometry import Go2PitchGeometry, load_go2_geometry
from gym import GYM_ROOT_DIR
from gym.utils.joint_target_limits import feasible_target_bounds
from gym.utils.urdf_limits import parse_urdf_limits


GO2_URDF = Path(GYM_ROOT_DIR) / "resources/robots/go2/urdf/go2.urdf"
JOINTS = [
    f"{leg}_{part}_joint"
    for leg in ("FL", "FR", "RL", "RR")
    for part in ("hip", "thigh", "calf")
]


class PPOHandstandDeployConfig(CustomConfig):
    task_name = "go2handstand"
    one_press_start = fixed_gains = True
    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
    ]
    custom_obs_sizes = {}
    default_dof_pos = 4 * [0.0, 0.66, -1.36]

    class DeployScaling:
        base_ang_vel = 0.3
        projected_gravity = 1.0
        dof_pos_obs = 4 * [1.0472, 2.53075, 0.94247]
        dof_vel = 4 * [2.0, 2.0, 4.0]
        dof_pos_target = 12 * [1.5]

    def configure_deploy(self, cfg):
        cfg.kp = 20.0
        cfg.kd = 0.5
        cfg.ctrl_freq = 100
        cfg.exp_moving_avg = False
        cfg.command_limits = dict.fromkeys(cfg.command_limits, 0.0)

    def validate_training_config(self, cfg, env, train_cfg):
        if list(train_cfg.actor.obs) != cfg.obs_vector or list(
            train_cfg.actor.actions
        ) != ["dof_pos_target"]:
            raise ValueError("Run observation or action layout differs from deployment")
        if not torch.equal(env.default_dof_pos[0], cfg.default_dof_pos):
            raise ValueError("Run nominal joint posture differs from deployment")
        for name in cfg.obs_vector:
            expected = torch.as_tensor(getattr(cfg.DeployScaling, name, 1.0))
            if not torch.equal(torch.as_tensor(env.scales.get(name, 1.0)), expected):
                raise ValueError(f"Run observation scale differs for {name}")
        scale = torch.as_tensor(cfg.DeployScaling.dof_pos_target)
        if not torch.equal(torch.as_tensor(env.scales["dof_pos_target"]), scale):
            raise ValueError("Run action scale differs from deployment")
        control = env.cfg.control
        if control.ctrl_frequency != cfg.ctrl_freq or any(
            control.stiffness[joint] != cfg.kp or control.damping[joint] != cfg.kd
            for joint in ("hip", "thigh", "calf")
        ):
            raise ValueError("Run control frequency or gains differ from deployment")

    @staticmethod
    def _maneuver_buffers():
        return {
            "ppo_handstand_previous_target": None,
            "ppo_handstand_sample_time": None,
            "ppo_handstand_last_tick": None,
            "ppo_handstand_start_time": None,
            "ppo_handstand_start_position": None,
            "ppo_handstand_stable_since": None,
            "ppo_handstand_crouch_bias": None,
            "ppo_handstand_last_prepare": None,
            "ppo_handstand_phase": "idle",
            "ppo_handstand_active": False,
            "ppo_handstand_snapshot_age_ms": None,
            "ppo_handstand_prewrite_age_ms": None,
            "ppo_handstand_inference_ms": None,
            "ppo_handstand_pitch_blend": 0.0,
            "ppo_handstand_next_pitch_blend": 0.0,
            "ppo_handstand_foot_force": None,
            "ppo_handstand_gravity": None,
            "ppo_handstand_gyro": None,
            "ppo_handstand_measured_position": None,
            "ppo_handstand_measured_velocity": None,
            "ppo_handstand_upright": False,
        }

    def reset_maneuver(self, controller):
        for name, value in self._maneuver_buffers().items():
            setattr(controller, name, value)

    def begin_maneuver(self, controller, msg):
        self.reset_maneuver(controller)
        try:
            self._validate_snapshot_and_get_gyro(controller, msg)
            self._require_starting_stance(controller)
        finally:
            self.reset_maneuver(controller)

    def get_custom_buffers_dict(self):
        return self._maneuver_buffers()

    def initialize_controller(self, controller):
        if controller.cfg.ctrl_freq != 100:
            raise ValueError("PPO handstand requires the training control frequency")
        model = load_go2_geometry(GO2_URDF)
        controller.ppo_handstand_bounds = torch.tensor(
            model.jnt_range[[model.joint(name).id for name in JOINTS]]
        )
        limits = parse_urdf_limits(GO2_URDF)
        controller.ppo_handstand_slew = torch.tensor(
            [limits[joint][1] for joint in JOINTS]
        ) * (0.7 / controller.cfg.ctrl_freq)
        controller.ppo_handstand_effort = torch.tensor(
            [limits[joint][0] for joint in JOINTS]
        )
        if getattr(controller.cfg, "handstand_pitch_feedback", None):
            controller.ppo_handstand_pitch_geometry = Go2PitchGeometry(model, JOINTS)

    def update_custom_buffers(self, controller, t):
        """Snapshot state is updated once in get_custom_obs_pieces."""

    def get_custom_obs_pieces(self):
        return {
            "base_ang_vel": self._validate_snapshot_and_get_gyro,
            "dof_pos_obs": lambda c, msg: (
                c.ppo_handstand_measured_position - c.cfg.default_dof_pos
            ),
            "dof_vel": lambda c, msg: c.ppo_handstand_measured_velocity,
            "dof_pos_target": self._previous_offset,
        }

    @staticmethod
    def _previous_offset(controller, msg):
        target = controller.ppo_handstand_previous_target
        if target is None:
            return torch.zeros_like(controller.cfg.default_dof_pos)
        return target - controller.cfg.default_dof_pos

    def _validate_snapshot_and_get_gyro(self, controller, msg):
        now = controller.lowstate_clock()
        sample_time = controller.last_lowstate_received_time
        if msg is None or sample_time is None or not 0 <= now - sample_time <= 0.015:
            raise ValueError("PPO handstand requires fresh LowState")
        tick = int(msg.tick)
        last_tick = controller.ppo_handstand_last_tick
        if not 0 <= tick < 2**32 or (
            last_tick is not None and not 0 < (tick - last_tick) % 2**32 < 2**31
        ):
            raise ValueError("PPO handstand requires advancing LowState ticks")
        gyro = deploy_utility._get_obs_base_ang_vel(controller, msg)
        quat = torch.tensor(msg.imu_state.quaternion)
        if not torch.isfinite(gyro).all() or not math.isclose(
            quat.norm().item(), 1.0, abs_tol=0.01
        ):
            raise ValueError("PPO handstand requires valid IMU observations")
        position = (
            deploy_utility._get_obs_dof_pos_obs(controller, msg)
            + controller.cfg.default_dof_pos
        )
        velocity = deploy_utility._get_obs_dof_vel(controller, msg)
        if not torch.isfinite(position).all() or not torch.isfinite(velocity).all():
            raise ValueError("PPO handstand requires finite joint telemetry")
        controller.ppo_handstand_measured_position = position
        controller.ppo_handstand_measured_velocity = velocity
        if getattr(controller.cfg, "handstand_pitch_feedback", None):
            force = torch.as_tensor(getattr(msg, "foot_force", []), dtype=torch.float32)
            controller.ppo_handstand_foot_force = (
                force[[1, 0, 3, 2]].clamp_min(0)
                if force.shape == (4,) and torch.isfinite(force).all()
                else None
            )
            controller.ppo_handstand_gravity = (
                deploy_utility._get_obs_projected_gravity(controller, msg)
            )
            controller.ppo_handstand_gyro = gyro
        controller.ppo_handstand_sample_time = sample_time
        controller.ppo_handstand_snapshot_age_ms = (now - sample_time) * 1000
        controller.ppo_handstand_upright = (
            abs(2 * (quat[1] * quat[3] - quat[0] * quat[2])) < 0.25
            and abs(2 * (quat[2] * quat[3] + quat[0] * quat[1])) < 0.25
            and 1 - 2 * (quat[1] ** 2 + quat[2] ** 2) > 0.9
        )
        controller.ppo_handstand_last_tick = tick
        return gyro

    @staticmethod
    def _phase(controller, phase):
        if controller.ppo_handstand_phase != phase:
            print(f"PPO handstand phase: {phase}")
            controller.ppo_handstand_phase = phase

    @staticmethod
    def _require_starting_stance(controller):
        position = controller.ppo_handstand_measured_position
        low, high = controller.ppo_handstand_bounds.T
        if not controller.ppo_handstand_upright or torch.any(
            (position < low) | (position > high)
        ):
            raise ValueError(
                "PPO handstand startup requires an upright, in-range stance"
            )

    def prepare_action(self, controller):
        if controller.ppo_handstand_active:
            return None
        now = controller.lowstate_clock()
        position = controller.ppo_handstand_measured_position
        speed = controller.ppo_handstand_measured_velocity.abs().max().item()
        previous = controller.ppo_handstand_previous_target
        self._require_starting_stance(controller)
        if controller.ppo_handstand_start_time is None:
            controller.ppo_handstand_start_time = now
            controller.ppo_handstand_start_position = position
        elapsed = now - controller.ppo_handstand_start_time
        if elapsed > 5.0:
            raise ValueError(
                "PPO handstand startup could not establish a stationary crouch"
            )
        start = controller.ppo_handstand_start_position
        nominal = controller.cfg.default_dof_pos
        crouch = nominal + nominal.new_tensor([0, 0.06, -0.12] * 4)
        fraction = max(0.0, min(1.0, (elapsed - 0.2) / 0.8))
        if fraction < 1.0:
            self._phase(controller, "settling" if fraction == 0 else "crouching")
            weight = fraction**2 * (3 - 2 * fraction)
            return torch.lerp(start, crouch, weight) - nominal
        error = crouch - position
        # Correct load-induced droop without changing the policy's PD gains.
        last_prepare = controller.ppo_handstand_last_prepare
        dt = 0.0 if last_prepare is None else min(max(now - last_prepare, 0), 0.02)
        controller.ppo_handstand_last_prepare = now
        bias = controller.ppo_handstand_crouch_bias
        if bias is None:
            bias = torch.zeros_like(crouch)
        bias = (bias + 3 * error * dt).clamp(-0.5, 0.5)
        controller.ppo_handstand_crouch_bias = bias
        low, high = controller.ppo_handstand_bounds.T
        target = (crouch + bias).clamp(low, high).float()
        tracking = error.abs().max().item()
        target_reached = previous is not None and (previous - target).abs().max() < 0.01
        stable = speed <= 0.2 and tracking <= 0.15 and target_reached
        if not stable:
            controller.ppo_handstand_stable_since = None
        elif controller.ppo_handstand_stable_since is None:
            controller.ppo_handstand_stable_since = now
        if (
            controller.ppo_handstand_stable_since is not None
            and now - controller.ppo_handstand_stable_since >= 0.25
        ):
            self._phase(controller, "launch")
            return None
        self._phase(controller, "stabilizing crouch")
        return target - nominal

    def validate_publication(self, controller):
        age = controller.lowstate_clock() - controller.ppo_handstand_sample_time
        controller.ppo_handstand_prewrite_age_ms = 1000 * age
        if not 0 <= age <= 0.015:
            raise deploy_utility.ObservationDeadlineExceeded(
                f"PPO observation age {age * 1000:.2f} ms before publication"
            )

    @staticmethod
    def command_gains(controller):
        if controller.ppo_handstand_phase in ("launch", "policy"):
            return controller.cfg.kp, controller.cfg.kd
        return 60.0, 5.0

    def _apply_pitch_feedback(self, controller, target):
        settings = getattr(controller.cfg, "handstand_pitch_feedback", None)
        phase = controller.ppo_handstand_phase
        force = controller.ppo_handstand_foot_force
        controller.ppo_handstand_next_pitch_blend = 0.0
        if settings is None or phase not in ("launch", "policy") or force is None:
            return
        geometry = controller.ppo_handstand_pitch_geometry
        correction, blend = geometry.correction(
            settings,
            1 / controller.cfg.ctrl_freq,
            controller.ppo_handstand_pitch_blend,
            controller.ppo_handstand_gravity,
            controller.ppo_handstand_gyro,
            controller.ppo_handstand_measured_position,
            force,
        )
        target[geometry.actuators] += correction
        controller.ppo_handstand_next_pitch_blend = blend

    def bound_command(self, controller, offset, kp_mult=1.0, kd_mult=1.0):
        if kp_mult != 1.0 or kd_mult != 1.0:
            raise ValueError("PPO handstand requires the training gains")
        target = offset + controller.cfg.default_dof_pos
        if not torch.isfinite(target).all():
            raise ValueError("PPO handstand produced a nonfinite target")
        previous = controller.ppo_handstand_previous_target
        position = controller.ppo_handstand_measured_position
        if previous is None:
            previous = position
        self._apply_pitch_feedback(controller, target)
        kp, kd = self.command_gains(controller)
        bounds = controller.ppo_handstand_bounds
        if getattr(controller.cfg, "handstand_pitch_feedback", None) and (
            controller.ppo_handstand_phase in ("launch", "policy")
        ):
            bounds = bounds + bounds.new_tensor([0.05, -0.05])
        low, high = feasible_target_bounds(
            bounds,
            previous,
            controller.ppo_handstand_slew,
            position,
            controller.ppo_handstand_measured_velocity,
            kp,
            kd,
            controller.ppo_handstand_effort,
        )
        gap = low - high
        if torch.any(gap > 0):
            joint = int(gap.argmax())
            velocity = controller.ppo_handstand_measured_velocity[joint]
            raise ValueError(
                "PPO command has no target within slew and effort limits "
                f"for {JOINTS[joint]}: measured={float(position[joint]):.4f} rad, "
                f"velocity={float(velocity):.4f} rad/s, "
                f"previous={float(previous[joint]):.4f} rad, "
                f"requested={float(target[joint]):.4f} rad, "
                f"interval=[{float(low[joint]):.4f}, {float(high[joint]):.4f}] rad"
            )
        return target.clamp(low, high).float()

    def on_command_sent(self, controller, command, accepted, t):
        if accepted is not True:
            raise ValueError("PPO handstand command publication failed")
        target = torch.tensor([motor.q for motor in command.motor_cmd[:12]])
        target = target[deploy_utility.UNITREE_TO_QGYM_JOINT_IDX]
        controller.ppo_handstand_previous_target = target
        controller.ppo_handstand_pitch_blend = controller.ppo_handstand_next_pitch_blend
        if controller.ppo_handstand_phase == "launch":
            controller.ppo_handstand_active = True
            self._phase(controller, "policy")
        with controller.last_action_lock:
            controller.last_action[0] = target - controller.cfg.default_dof_pos

    @staticmethod
    def record_inference_duration(controller, elapsed):
        controller.ppo_handstand_inference_ms = elapsed * 1000

    def runtime_status(self, controller):
        return {
            "phase": controller.ppo_handstand_phase,
            "selected_lowstate_age_ms": controller.ppo_handstand_snapshot_age_ms,
            "prewrite_lowstate_age_ms": controller.ppo_handstand_prewrite_age_ms,
            "policy_inference_ms": controller.ppo_handstand_inference_ms,
        }
