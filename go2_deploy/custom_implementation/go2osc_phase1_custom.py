"""CustomConfig adapter for the 65-observation Phase 1 Go2Osc policy."""

import math

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig


class Go2OscPhase1Custom(CustomConfig):
    task_name = "go2osc"
    policy_phase = "phase1"
    ctrl_freq = 50
    kp = 20.0
    kd = 0.5
    exp_moving_avg = False
    command_limits = {"lin_vel_x": 0.7, "lin_vel_y": 0.0, "yaw_vel": 0.0}
    default_dof_pos = [0.0, 0.66, -1.36] * 4

    # Provisional estimates from logs/deploy/sidharth-logs/foot_force_analysis.json.
    # Channel order was not identified, so verify it on the deployment robot.
    force_calibration = {
        "field": "foot_force",
        "offsets": [12.0, 8.0, 11.0, 12.0],
        "gains": [1.5994565217391306] * 4,
        "order": [0, 1, 2, 3],
        "mass_kg": 15.0,
    }
    joint_position_limits = None
    hardware_approved = False
    max_sensor_age_s = 0.1

    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "commands",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
        "phase_obs",
        "phase_frequency",
        "measured_grf",
        "target_grf",
    ]
    custom_obs_sizes = {
        "phase_obs": 8,
        "phase_frequency": 4,
        "measured_grf": 4,
        "target_grf": 4,
    }

    class DeployScaling:
        base_ang_vel = 0.3
        commands = [3.0, 1.0, 3.0]
        dof_pos_obs = [1.0472, 2.53075, 0.94247] * 4
        dof_vel = [2.0, 2.0, 4.0] * 4
        dof_pos_target = [0.2, 0.3, 0.3] * 4

    def get_custom_buffers_dict(self):
        phase = 2 * math.pi * torch.rand(4)
        return {
            "phase": phase,
            "phase_obs": torch.cat((phase.sin(), phase.cos())),
            "phase_frequency": torch.full((4,), 2.0),
            "measured_grf": torch.zeros(4),
            "target_grf": (math.pi / 4) * (-phase.sin()).clamp_min(0),
            "last_osc_update_t": None,
        }

    def update_custom_buffers(self, main_controller, t):
        if self.force_calibration is None:
            raise RuntimeError("Measured foot-force calibration is required")
        with main_controller.last_lowstate_msg_lock:
            if t - main_controller.last_lowstate_time > self.max_sensor_age_s:
                raise RuntimeError("Stale LowState foot-force data")
            msg = main_controller.last_lowstate_msg
            if msg is None:
                raise RuntimeError("No LowState foot-force data")
            field = self.force_calibration["field"]
            if field not in ("foot_force", "foot_force_est"):
                raise ValueError("Invalid foot-force sensor field")
            raw = tuple(getattr(msg, field))

        last_t = main_controller.last_osc_update_t
        dt = 0.0 if last_t is None else t - last_t
        if not math.isfinite(t) or not 0.0 <= dt <= 0.1:
            raise ValueError("Invalid oscillator update interval")
        force = self.normalize_force(raw, self.force_calibration)
        feedback = force.clamp(max=1.0)
        phase = main_controller.phase
        substeps = max(1, math.ceil(dt / 0.005))
        for _ in range(substeps):
            rate = 2.0 - feedback * phase.cos()
            phase = (phase + 2 * math.pi * rate * dt / substeps).remainder(2 * math.pi)
        main_controller.phase = phase
        main_controller.phase_obs = torch.cat((phase.sin(), phase.cos()))
        main_controller.phase_frequency = 2.0 - feedback * phase.cos()
        main_controller.measured_grf = force
        main_controller.target_grf = (math.pi / 4) * (-phase.sin()).clamp_min(0)
        main_controller.last_osc_update_t = t

    def validate_hardware(self, cfg):
        self.validate_common_hardware(cfg)
        calibration = self.force_calibration
        if calibration is None:
            raise RuntimeError("Measured foot-force calibration is required")
        if calibration["field"] not in ("foot_force", "foot_force_est"):
            raise ValueError("Invalid foot-force sensor field")
        self.normalize_force(calibration["offsets"], calibration)

    def validate_common_hardware(self, cfg):
        if (cfg.ctrl_freq, cfg.kp, cfg.kd, cfg.exp_moving_avg) != (
            self.ctrl_freq,
            self.kp,
            self.kd,
            self.exp_moving_avg,
        ) or cfg.command_limits != self.command_limits:
            raise RuntimeError("Deployment settings do not match training")
        if not self.hardware_approved:
            raise RuntimeError("Hardware configuration not approved")
        if self.joint_position_limits is None:
            raise RuntimeError("Robot-specific joint limits are required")
        lower, upper = map(torch.as_tensor, self.joint_position_limits)
        if any(limit.shape != (12,) for limit in (lower, upper)):
            raise ValueError("Expected 12 lower and upper joint limits")
        if (
            not torch.isfinite(torch.cat((lower, upper))).all()
            or not (lower < upper).all()
        ):
            raise ValueError("Invalid joint position limits")

    def validate_action(self, controller, action):
        self.validate_joint_target(controller.cfg, action)
        vx, vy, yaw = controller.last_command.tolist()
        if not (0.3 - 1e-6 <= vx <= 0.7 + 1e-6 and vy == yaw == 0):
            raise RuntimeError("Phase 1 command outside straight-line training range")

    def validate_joint_target(self, cfg, action):
        lower, upper = map(torch.as_tensor, self.joint_position_limits)
        if action.shape != (12,) or not torch.isfinite(action).all():
            raise ValueError("Invalid Phase 1 actor output")
        target = cfg.default_dof_pos + action
        if not ((target >= lower) & (target <= upper)).all():
            raise ValueError("Phase 1 joint target outside the approved limits")

    def get_custom_obs_pieces(self):
        return {
            "phase_obs": lambda controller, _: controller.phase_obs,
            "phase_frequency": lambda controller, _: controller.phase_frequency,
            "measured_grf": lambda controller, _: controller.measured_grf,
            "target_grf": lambda controller, _: controller.target_grf,
        }

    @staticmethod
    def normalize_force(raw, calibration):
        """Convert calibrated sensor readings to canonical body-weight fractions."""
        raw = torch.as_tensor(raw, dtype=torch.float32)
        offsets = torch.as_tensor(calibration["offsets"], dtype=torch.float32)
        gains = torch.as_tensor(calibration["gains"], dtype=torch.float32)
        order = list(calibration["order"])
        mass = float(calibration["mass_kg"])
        if any(value.shape != (4,) for value in (raw, offsets, gains)):
            raise ValueError("Expected four readings, offsets and gains")
        if not torch.isfinite(torch.cat((raw, offsets, gains))).all():
            raise ValueError("Nonfinite foot-force readings or calibration")
        if sorted(order) != [0, 1, 2, 3] or (gains == 0).any():
            raise ValueError("Invalid foot-force ordering or gains")
        if not math.isfinite(mass) or mass <= 0:
            raise ValueError("A positive measured robot mass is required")
        return ((raw - offsets) * gains)[order].clamp_min(0) / (9.81 * mass)
