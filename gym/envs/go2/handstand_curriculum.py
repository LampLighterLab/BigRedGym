"""Normal-gravity reset curriculum, advanced by completed-episode hold success."""

import math

import torch

from pathlib import Path
from xml.etree import ElementTree

from gym import GYM_ROOT_DIR
from gym.utils.torch_quat import quat_apply, quat_from_euler_xyz


_urdf = ElementTree.parse(Path(GYM_ROOT_DIR) / "resources/robots/go2/urdf/go2.urdf")
LEG_LENGTH = abs(
    float(_urdf.find(".//joint[@name='FL_calf_joint']/origin").get("xyz").split()[2])
)
FOOT_RADIUS = float(
    _urdf.find(".//link[@name='FL_foot']/collision/geometry/sphere").get("radius")
)
# Origins used by the handstand reset's analytic foot placement.
GO2_HIP_X = tuple(
    float(_urdf.find(f".//joint[@name='{leg}_hip_joint']/origin").get("xyz").split()[0])
    for leg in ("FL", "FR", "RL", "RR")
)
GO2_FOOT_Y = tuple(
    sum(
        float(
            _urdf.find(f".//joint[@name='{leg}_{joint}_joint']/origin")
            .get("xyz")
            .split()[1]
        )
        for joint in ("hip", "thigh")
    )
    for leg in ("FL", "FR", "RL", "RR")
)
STANDING_THIGH = 0.66


class HandstandCurriculum:
    def _init_handstand_curriculum(self):
        c = self.cfg.handstand_curriculum
        n = len(c.pitch_degrees)
        if not (n == len(c.tilt_noise_degrees) == len(c.angular_velocity_noise)):
            raise ValueError("handstand curriculum level arrays must have equal length")
        if not 0 <= c.initial_level < n:
            raise ValueError("handstand initial_level is outside the curriculum")
        if not (
            0 <= c.replay_fraction < 1
            and 0 <= c.standing_fraction < 1
            and c.replay_fraction + c.standing_fraction < 1
        ):
            raise ValueError(
                "handstand reset mixture fractions must sum to less than 1"
            )
        if c.min_episodes < 1 or c.required_batches < 1 or c.hold_seconds <= 0:
            raise ValueError(
                "handstand curriculum requires positive episode/hold settings"
            )
        if not 0 < c.success_fraction <= 1 or not 0 < c.hold_score <= 1:
            raise ValueError("handstand success and hold thresholds must be in (0, 1]")
        self.curriculum_level = c.initial_level
        self.curriculum_success_rate = 0.0
        self._curriculum_episodes = 0
        self._curriculum_successes = 0
        self._curriculum_passes = 0
        self._hold_time = torch.zeros(self.num_envs, device=self.device)
        self._best_hold = torch.zeros_like(self._hold_time)
        self._reset_stage = torch.zeros_like(self._hold_time)
        self._reset_level = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._primary_reset = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._episode_active = torch.zeros_like(self._primary_reset)
        robust = getattr(self.cfg, "robustness", None)
        self.log_hold_diagnostics = getattr(robust, "log_hold_diagnostics", False)
        if self.log_hold_diagnostics:
            self._drop_counts = torch.zeros(11, device=self.device)
            self._drop_measures = torch.zeros(4, device=self.device)
            self._completed_hold_s = torch.zeros((), device=self.device)
            self._completed_five_s = torch.zeros((), device=self.device)
        self._curriculum_pitch = torch.tensor(c.pitch_degrees, device=self.device)
        self._curriculum_tilt = torch.tensor(c.tilt_noise_degrees, device=self.device)
        self._curriculum_velocity = torch.tensor(
            c.angular_velocity_noise, device=self.device
        )

    def _record_handstand_episodes(self, reset_mask):
        c = self.cfg.handstand_curriculum
        if not c.enabled:
            return
        # Manual resets and episodes drawn from easier replay cannot promote a level.
        eligible = (
            reset_mask
            & self._episode_active
            & self._primary_reset
            & (self._reset_level == self.curriculum_level)
            & (self.terminated | self.timed_out)
        )
        self._curriculum_episodes += int(eligible.sum().item())
        if getattr(self, "log_hold_diagnostics", False):
            self._completed_hold_s += (self._best_hold * eligible).sum()
            self._completed_five_s += (eligible & (self._best_hold >= 5 - 1e-5)).sum()
        hold_seconds = c.hold_seconds
        if getattr(self, "four_foot_randomization", False):
            hold_seconds = self.cfg.robustness.hold_seconds_by_level[
                self.curriculum_level
            ]
        self._curriculum_successes += int(
            (eligible & (self._best_hold + 1e-5 >= hold_seconds)).sum().item()
        )
        if self._curriculum_episodes < c.min_episodes:
            return
        self.curriculum_success_rate = (
            self._curriculum_successes / self._curriculum_episodes
        )
        passed = self.curriculum_success_rate >= c.success_fraction
        self._curriculum_passes = self._curriculum_passes + 1 if passed else 0
        print(
            f"[handstand curriculum] level={self.curriculum_level} "
            f"hold_success={self.curriculum_success_rate:.1%} "
            f"episodes={self._curriculum_episodes}",
            flush=True,
        )
        if getattr(self, "log_hold_diagnostics", False):
            self._report_hold_diagnostics()
        self._curriculum_episodes = self._curriculum_successes = 0
        if (
            self._curriculum_passes >= c.required_batches
            and self.curriculum_level < len(c.pitch_degrees) - 1
        ):
            self.curriculum_level += 1
            self._curriculum_passes = 0
            print(
                f"[handstand curriculum] advancing to level {self.curriculum_level}",
                flush=True,
            )

    def _update_handstand_hold(self):
        c = self.cfg.handstand_curriculum
        # Called after termination checks; a body collision cannot count as a hold.
        held = (
            (self._reward_handstand_balance() >= c.hold_score)
            & ~self.terminated
            & ~self.timed_out
        )
        if getattr(self, "fixed_shape_reset_curriculum", False):
            held &= ~self._head_contact
        if getattr(self, "log_hold_diagnostics", False):
            self._record_hold_drop(held)
        self._hold_time[:] = torch.where(held, self._hold_time + self.dt, 0.0)
        self._best_hold[:] = torch.maximum(self._best_hold, self._hold_time)

    def _record_hold_drop(self, held):
        # Diagnose interruptions on eligible standing starts only. A hard stop,
        # head contact, or timeout takes priority over a weak balance factor.
        dropped = (self._hold_time > 0) & ~held & self._primary_reset
        dropped &= self._reset_level == self.curriculum_level
        support, sharing, rear, upright, clearance, extension, angular, linear = (
            self._handstand_balance_factors()
        )
        factors = torch.stack(
            (
                support,
                sharing,
                rear,
                upright,
                clearance,
                extension,
                torch.exp(-angular),
                torch.exp(-linear),
            ),
            dim=1,
        )
        reason = factors.argmin(dim=1)
        reason = torch.where(self._head_contact, 8, reason)
        reason = torch.where(self.terminated, 9, reason)
        reason = torch.where(self.timed_out, 10, reason)
        self._drop_counts.scatter_add_(0, reason, dropped.to(self._drop_counts.dtype))
        loads = self._handstand_loads()[:, :2].amin(dim=1)
        slip = (
            self._rigid_body_lin_vel[:, self.feet_indices[:2], :2]
            .norm(dim=2)
            .amax(dim=1)
        )
        clearance_m = self._rear_clearance().amin(dim=1)
        angular_rad_s = self.base_ang_vel.norm(dim=1)
        measures = torch.stack((loads, slip, clearance_m, angular_rad_s), dim=1)
        self._drop_measures.add_(torch.where(dropped[:, None], measures, 0).sum(dim=0))

    def _report_hold_diagnostics(self):
        names = (
            "front_load",
            "load_sharing",
            "rear_contact",
            "tilt",
            "rear_clearance",
            "rear_extension",
            "angular_velocity",
            "linear_velocity",
            "head_contact",
            "terminated",
            "timeout",
        )
        counts = self._drop_counts.int().tolist()
        total = sum(counts)
        means = (self._drop_measures / max(1, total)).tolist()
        mean_hold = float(self._completed_hold_s) / self._curriculum_episodes
        five_s = float(self._completed_five_s) / self._curriculum_episodes
        reasons = " ".join(
            f"{name}={count}" for name, count in zip(names, counts) if count
        )
        print(
            f"[handstand hold] mean_best_s={mean_hold:.3f} success_5s={five_s:.1%} "
            f"drop_count={total} {reasons or 'no_interruptions'}",
            flush=True,
        )
        if total:
            print(
                f"[handstand hold drop] front_min_bw={means[0]:.3f} "
                f"front_speed_m_s={means[1]:.3f} rear_clearance_m={means[2]:.3f} "
                f"angular_rad_s={means[3]:.3f}",
                flush=True,
            )
        self._drop_counts.zero_()
        self._drop_measures.zero_()
        self._completed_hold_s.zero_()
        self._completed_five_s.zero_()

    def reset_to_handstand(self, reset_mask):
        """Sample a pose, rotate its leg geometry, and place front feet at terrain."""
        c = self.cfg.handstand_curriculum
        ids = reset_mask.nonzero(as_tuple=False).flatten()
        count = ids.numel()
        if count == 0:
            return
        level = self.curriculum_level
        levels = torch.full((count,), level, device=self.device, dtype=torch.long)
        primary = torch.ones(count, device=self.device, dtype=torch.bool)
        if c.enabled and level > 0:
            draw = torch.rand(count, device=self.device)
            replay = draw < c.replay_fraction
            levels[replay] = torch.randint(level, (count,), device=self.device)[replay]
            standing = (draw >= c.replay_fraction) & (
                draw < c.replay_fraction + c.standing_fraction
            )
            # -1 is a complete standing reset, never used as a promotion sample.
            levels[standing] = -1
            primary = ~(replay | standing)
        if not c.enabled:
            levels.fill_(-1)
            primary.fill_(False)
        table_ids = levels.clamp(min=0)
        pitch = torch.deg2rad(self._curriculum_pitch[table_ids])
        tilt = torch.deg2rad(self._curriculum_tilt[table_ids])
        standing = levels == -1
        pitch[standing] = 0
        tilt[standing] = 0
        # A zero-pitch final level is a true four-foot standing reset.
        standing |= pitch == 0
        nominal_pitch = pitch.clone()
        pitch += (2 * torch.rand(count, device=self.device) - 1) * tilt
        roll = (2 * torch.rand(count, device=self.device) - 1) * tilt
        fixed_shape = getattr(self, "fixed_shape_reset_curriculum", False)
        yaw = torch.zeros_like(roll)
        if not fixed_shape:
            yaw = (2 * torch.rand(count, device=self.device) - 1) * math.pi
        quat = quat_from_euler_xyz(roll, pitch, yaw)
        fraction = (nominal_pitch / (math.pi / 2)).clamp(0, 1)
        knee = (
            -2 * STANDING_THIGH * (1 - fraction)
            + self.cfg.reward_settings.kick_knee_target * fraction
        )
        joints = torch.zeros(count, 4, 3, device=self.device)
        joints[:, :, 2] = knee[:, None]
        # Front feet stay below the front hips in world coordinates.
        joints[:, :2, 1] = (-nominal_pitch - knee / 2)[:, None]
        rear_thigh = (
            STANDING_THIGH * (1 - fraction) + (math.pi / 2 - knee / 2) * fraction
        )
        joints[:, 2:, 1] = rear_thigh[:, None]
        if getattr(self, "robustness_enabled", False):
            robust = self.cfg.robustness
            crouch = (2 * torch.rand(count, device=self.device) - 1) * (
                robust.handoff_position_jitter
            )
            joints[standing, :, 1] = (
                joints.new_tensor(robust.handoff_thigh) + (crouch[standing, None])
            )
            joints[standing, :, 2] = joints.new_tensor(robust.handoff_calf) - (
                2 * crouch[standing, None]
            )
            if getattr(robust, "four_foot_only", False):
                # Opposite front/rear angles vary stance length at equal height.
                low, high = robust.crouch_thigh_range
                severity = 0.0
                if not fixed_shape:
                    severity = 0.60 + 0.40 * level / (len(c.pitch_degrees) - 1)
                thigh = STANDING_THIGH + severity * (
                    low
                    + (high - low) * torch.rand(count, device=self.device)
                    - STANDING_THIGH
                )
                sweep = (2 * torch.rand(count, device=self.device) - 1) * (
                    severity * robust.stance_sweep_max
                )
                joints[:, :, 1] = thigh[:, None] + sweep[:, None] * joints.new_tensor(
                    [1, 1, -1, -1]
                )
                joints[:, :, 2] = -2 * thigh[:, None]
                quat = quat_from_euler_xyz(
                    torch.zeros_like(yaw), torch.zeros_like(yaw), yaw
                )
                if robust.transfer_enabled:
                    # Vary roll and pitch while keeping the four feet coplanar.
                    tilt_limit = math.radians(robust.transfer_start_tilt_deg[level])
                    roll = (2 * torch.rand(count, device=self.device) - 1) * tilt_limit
                    pitch = (2 * torch.rand(count, device=self.device) - 1) * tilt_limit
                    thigh, calf = joints[:, :, 1], joints[:, :, 2]
                    x = -LEG_LENGTH * (thigh.sin() + (thigh + calf).sin())
                    z = -LEG_LENGTH * (thigh.cos() + (thigh + calf).cos())
                    hip_x = x + x.new_tensor(GO2_HIP_X)
                    foot_y = x.new_tensor(GO2_FOOT_Y)
                    # Invert the world-Z row of the body rotation at fixed X/Y.
                    adjusted_z = (
                        z
                        + pitch.sin()[:, None] * hip_x
                        - (pitch.cos() * roll.sin())[:, None] * foot_y
                    ) / (pitch.cos() * roll.cos())[:, None]
                    distance = torch.hypot(x, adjusted_z)
                    cosine = (distance / (2 * LEG_LENGTH)).clamp(0, 1)
                    adjusted_calf = -2 * torch.acos(cosine)
                    adjusted_thigh = torch.atan2(-x, -adjusted_z) - adjusted_calf / 2
                    angles = torch.stack((adjusted_thigh, adjusted_calf), dim=-1)
                    limits = self.dof_pos_limits[self.actuated_dof_indices].reshape(
                        4, 3, 2
                    )
                    within_limits = (angles >= limits[:, 1:, 0]) & (
                        angles <= limits[:, 1:, 1]
                    )
                    fits = within_limits.all(dim=(1, 2))
                    fits &= (distance <= 2 * LEG_LENGTH - 0.002).all(dim=1)
                    joints[:, :, 1] = torch.where(fits[:, None], adjusted_thigh, thigh)
                    joints[:, :, 2] = torch.where(fits[:, None], adjusted_calf, calf)
                    quat = quat_from_euler_xyz(roll * fits, pitch * fits, yaw)

        # FK for Go2's equal-link legs, with zero hip abduction.
        thigh, calf = joints[:, :, 1], joints[:, :, 2]
        feet = torch.zeros(count, 4, 3, device=self.device)
        feet[:, :, 0] = torch.tensor(GO2_HIP_X, device=self.device) - LEG_LENGTH * (
            thigh.sin() + (thigh + calf).sin()
        )
        feet[:, :, 1] = torch.tensor(GO2_FOOT_Y, device=self.device)
        feet[:, :, 2] = -LEG_LENGTH * (thigh.cos() + (thigh + calf).cos())
        world_feet = quat_apply(quat[:, None, :].expand(-1, 4, -1), feet)
        root = torch.zeros(count, 13, device=self.device)
        if not fixed_shape and getattr(
            getattr(self.cfg, "robustness", None), "four_foot_only", False
        ):
            root[:, :2] = torch.rand(count, 2, device=self.device) - 0.5
        root[:, 2] = FOOT_RADIUS + c.ground_clearance - world_feet[:, :, 2].amin(dim=1)
        root[:, 3:7] = quat
        velocity_noise = self._curriculum_velocity[table_ids].clone()
        velocity_noise[standing] = 0
        root[:, 10:13] = (
            2 * torch.rand(count, 3, device=self.device) - 1
        ) * velocity_noise[:, None]
        self.root_states[ids] = root
        self.dof_pos[ids[:, None], self.actuated_dof_indices] = joints.flatten(1)
        self.dof_vel[ids] = 0
        if getattr(self, "robustness_enabled", False):
            noise = (
                0.0
                if getattr(self.cfg.robustness, "four_foot_only", False)
                else self.cfg.robustness.handoff_velocity_jitter
            )
            velocity = (2 * torch.rand_like(joints) - 1) * noise
            self.dof_vel[ids[:, None], self.actuated_dof_indices] = (
                velocity * standing[:, None, None]
            ).flatten(1)
        stages = torch.where(nominal_pitch >= math.radians(85), 2.0, 1.0)
        stages[standing] = 0
        self._reset_stage[ids] = stages
        self._reset_level[ids] = levels
        self._primary_reset[ids] = primary

    def training_state_dict(self):
        """Persist curriculum progress, not transient robot states."""
        state = {
            "handstand_curriculum": {
                "level": self.curriculum_level,
                "episodes": self._curriculum_episodes,
                "successes": self._curriculum_successes,
                "passes": self._curriculum_passes,
                "success_rate": self.curriculum_success_rate,
            }
        }

        if getattr(self, "pitch_feedback", False):
            state["handstand_pitch_feedback"] = dict(self._pitch_settings)
        return state

    @torch.inference_mode()
    def load_training_state_dict(self, state):
        saved = state.get("handstand_curriculum")
        if saved is None:
            return
        level = int(saved["level"])
        if not 0 <= level < len(self.cfg.handstand_curriculum.pitch_degrees):
            raise ValueError("checkpoint handstand curriculum level is out of range")
        self.curriculum_level = level
        self._curriculum_episodes = int(saved["episodes"])
        self._curriculum_successes = int(saved["successes"])
        self._curriculum_passes = int(saved["passes"])
        self.curriculum_success_rate = float(saved["success_rate"])
        self._episode_active.zero_()
        self.reset()
