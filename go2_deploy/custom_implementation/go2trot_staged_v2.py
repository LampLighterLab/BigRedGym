"""Standalone deployment profile for the finalized staged_research_v2 Go2 policies."""

import math

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig


class Go2TrotStagedV2(CustomConfig):
    task_name = "go2trot_staged_v2"
    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "commands",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
        "phase_obs",
        "phase_frequency",
    ]
    custom_obs_sizes = {"phase_obs": 2, "phase_frequency": 1}
    obs_widths = (3, 3, 3, 12, 12, 12, 2, 1)
    legs = ("FL", "FR", "RL", "RR")
    joint_types = ("hip", "thigh", "calf")
    joint_names = tuple(
        f"{leg}_{joint}_joint"
        for leg in ("FL", "FR", "RL", "RR")
        for joint in ("hip", "thigh", "calf")
    )
    default_dof_pos = 4 * [0.0, 0.96, -1.36]

    policy_frequency = 50
    standalone_checkpoint = True
    publish_frequency = 100
    policy_command_limits = {"lin_vel_x": 1.0, "lin_vel_y": 0.0, "yaw_vel": 0.0}
    gait_frequency = 2.0
    reset_phase = 0.0
    ramp_s = 0.25
    motion_threshold = 0.05
    leg_phase_cycles = (0.0, 0.5, 0.5, 0.0)
    gait_amplitudes = 4 * [0.0, -0.15, 0.3]
    gait_offsets = [0.0] * 12
    _hip_limits = [-1.0472, 1.0472]
    _calf_limits = [-2.7227, -0.83776]
    joint_limits = 2 * [_hip_limits, [-1.5708, 3.4907], _calf_limits] + 2 * [
        _hip_limits,
        [-0.5236, 4.5379],
        _calf_limits,
    ]

    class DeployScaling:
        base_ang_vel = 0.3
        projected_gravity = 1.0
        commands = [3, 1, 3]
        dof_pos_obs = 4 * [1.0472, 2.53075, 0.94247]
        dof_vel = 4 * [2.0, 2.0, 4.0]
        dof_pos_target = 4 * [0.2, 0.3, 0.3]
        phase_obs = 1.0
        phase_frequency = 1.0

    def __init__(self):
        self._joint_phase_offsets = (
            2 * math.pi * torch.tensor(self.leg_phase_cycles, dtype=torch.float32)
        ).repeat_interleave(3)
        self._amplitudes = torch.tensor(self.gait_amplitudes, dtype=torch.float32)
        self._offsets = torch.tensor(self.gait_offsets, dtype=torch.float32)
        self._limits = torch.tensor(self.joint_limits, dtype=torch.float32)
        self._policy_dt = 1 / self.policy_frequency

    def get_custom_buffers_dict(self):
        return {
            "phase": self.reset_phase,
            "phase_frequency": self.gait_frequency,
            "gait_ramp": torch.zeros((), dtype=torch.float32),
            "gait_reference_blend": torch.zeros((), dtype=torch.float32),
        }

    def update_custom_buffers(self, main_controller, t):
        # The oscillator advances after each policy target, independent of the
        # motor publisher's wall clock.
        pass

    def get_custom_obs_pieces(self):
        return {
            "phase_obs": self._get_obs_phase,
            "phase_frequency": self._get_obs_phase_frequency,
        }

    @staticmethod
    def _get_obs_phase(controller, _lowstate):
        phase = controller.gait_ramp.new_tensor(controller.phase)
        return torch.stack((phase.sin(), phase.cos()))

    @staticmethod
    def _get_obs_phase_frequency(controller, _lowstate):
        return controller.gait_ramp.new_tensor([controller.phase_frequency])

    def constrain_policy_command(self, command):
        limited = torch.zeros_like(command)
        limited[0] = command[0].clamp(0.0, self.policy_command_limits["lin_vel_x"])
        return limited

    def process_policy_action(self, controller, scaled_action):
        command = controller.last_command
        moving = (command[:2].square().sum() > self.motion_threshold**2) | (
            command[2].abs() > self.motion_threshold
        )
        direction = moving.to(controller.gait_ramp).mul_(2).sub_(1)
        u = controller.gait_ramp.add_(direction, alpha=self._policy_dt / self.ramp_s)
        u.clamp_(0, 1)
        blend = u.square() * (3 - 2 * u)
        controller.gait_reference_blend = blend
        phase = scaled_action.new_tensor(controller.phase)
        reference = (
            self._offsets + self._amplitudes * (phase + self._joint_phase_offsets).sin()
        )
        target = controller.cfg.default_dof_pos + scaled_action + blend * reference
        lower, upper = self._limits.unbind(1)

        # The same phase feeds the actor and the reference. Advance for the next
        # observation, including while standing or finishing the gait ramp down.
        frequency = phase.new_tensor(controller.phase_frequency)
        phase.add_(2 * math.pi * self._policy_dt * frequency).remainder_(2 * math.pi)
        controller.phase = phase.item()
        return target.clamp(min=lower, max=upper)

    def policy_metadata(self):
        return {
            "profile": "staged_research_v2",
            "version": 1,
            "actor_hz": self.policy_frequency,
            "publish_hz": self.publish_frequency,
            "gait_hz": self.gait_frequency,
            "reference_mode": "additive",
            "phase_offsets_cycles": list(self.leg_phase_cycles),
            "reset_phase_rad": self.reset_phase,
            "ramp_s": self.ramp_s,
            "motion_threshold": self.motion_threshold,
            "joint_names": list(self.joint_names),
            "joint_limits_rad": self._limits.tolist(),
            "joint_amplitudes_rad": self.gait_amplitudes,
            "joint_offsets_rad": self.gait_offsets,
            "previous_action": "scaled_actor_residual",
            "policy_ema": False,
        }

    def _observation_scales(self):
        return {name: getattr(self.DeployScaling, name) for name in self.obs_vector}

    def validate_policy_config(self, cfg):
        if cfg.ctrl_freq != self.publish_frequency:
            raise ValueError("Staged Go2 requires a 100 Hz motor command publisher")
        if cfg.obs_vector != self.obs_vector:
            raise ValueError("Staged Go2 bundle has a different observation order")
        if tuple(cfg.obs_sizes[name] for name in cfg.obs_vector) != self.obs_widths:
            raise ValueError("Staged Go2 bundle has different observation widths")
        for name, expected in self._observation_scales().items():
            actual = getattr(cfg.DeployScaling, name, None)
            if actual is None or not torch.equal(
                torch.as_tensor(actual, dtype=torch.float32),
                torch.as_tensor(expected, dtype=torch.float32),
            ):
                raise ValueError(f"Staged Go2 bundle has a different scale for {name}")
        if not torch.equal(
            cfg.default_dof_pos, cfg.default_dof_pos.new_tensor(self.default_dof_pos)
        ):
            raise ValueError("Staged Go2 bundle has different default joint positions")
        if cfg.command_limits != self.policy_command_limits:
            raise ValueError("Staged Go2 bundle has different command limits")

    def _validate_checkpoint_profile(self, checkpoint):
        profile = checkpoint["controller_profile"]
        actor = profile["train_config"]["actor"]
        env = profile["env_config"]
        control = env["control"]
        joint_angles = env["init_state"]["default_joint_angles"]
        nominal = [
            joint_angles[name] if name in joint_angles else joint_angles[name[3:]]
            for name in self.joint_names
        ]
        offsets = dict(
            zip(
                (f"{leg}_foot" for leg in self.legs), self.leg_phase_cycles, strict=True
            )
        )
        _require_fields("checkpoint", checkpoint, {"iter": 400})
        _require_fields(
            "profile",
            profile,
            {
                "version": 1,
                "ramp_s": self.ramp_s,
                "motion_threshold": self.motion_threshold,
                "actuated_joint_names": list(self.joint_names),
                "joint_limits_rad": self._limits.tolist(),
            },
        )
        _require_fields(
            "controller options",
            profile["options"],
            {
                "reference_mode": "additive",
                "physics_hz": self.policy_frequency,
                "clip_joint_targets": True,
                "coordination_reward": "paired-contact",
                "command_curriculum": "stand-walk",
            },
        )
        _require_fields(
            "actor",
            actor,
            {
                "obs": self.obs_vector,
                "actions": ["dof_pos_target"],
                "frequency": self.policy_frequency,
                "hidden_dims": [256, 256, 128],
                "activation": "elu",
                "normalize_obs": False,
                "smooth_exploration": False,
                "disable_actions": False,
            },
        )
        _require_fields("environment", env, {"sim_dt": self._policy_dt})
        _require_fields(
            "command ranges",
            env["commands"]["ranges"],
            {
                "lin_vel_x": [0.0, 0.5, 1.0],
                "lin_vel_y": 0.0,
                "yaw_vel": 0.0,
            },
        )
        _require_fields(
            "training controller",
            control,
            {
                "ctrl_dt": self._policy_dt,
                "ctrl_frequency": self.policy_frequency,
                "decimation": 1,
                "gait_freq": [self.gait_frequency] * 2,
                "gait_joint_amplitudes": self.gait_amplitudes,
                "gait_joint_offsets": self.gait_offsets,
                "gait_phase_offsets": offsets,
                "stiffness": dict.fromkeys(self.joint_types, 20.0),
                "damping": dict.fromkeys(self.joint_types, 0.5),
            },
        )
        if nominal != self.default_dof_pos:
            raise ValueError(
                "Staged Go2 checkpoint has different default joint positions"
            )
        scales = {name: env["scaling"].get(name, 1.0) for name in self.obs_vector}
        _require_fields("scaling", scales, self._observation_scales())
        return actor

    def load_checkpoint_actor(self, checkpoint):
        # Actor inference only. The training environment and snapshot registry
        # are unnecessary because the checkpoint records the resolved profile.
        from learning.modules.actor import Actor

        try:
            profile = self._validate_checkpoint_profile(checkpoint)
            weights = checkpoint["actor_state_dict"]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"Missing or invalid staged Go2 checkpoint field {exc}"
            ) from exc
        actor = Actor(
            num_obs=sum(self.obs_widths),
            num_actions=len(self.joint_names),
            hidden_dims=profile["hidden_dims"],
            activation=profile["activation"],
            normalize_obs=profile["normalize_obs"],
        )
        actor.load_state_dict(weights, strict=True)
        if any(not torch.isfinite(weight).all() for weight in actor.parameters()):
            raise ValueError(
                "Staged Go2 checkpoint contains nonfinite actor parameters"
            )
        return actor.eval().requires_grad_(False)


def _require_fields(section, saved, expected):
    for key, value in expected.items():
        if saved.get(key) != value:
            raise ValueError(f"Incompatible staged Go2 checkpoint {section}.{key}")
