"""Deployment observations and wireless controls for the V36 Go2 jump policy."""

import math

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig
from go2_deploy.state import State
from go2_deploy.utility import deploy_utility


_OBS_SIZES = {
    "base_ang_vel": 3,
    "projected_gravity": 3,
    "time_since_trigger": 1,
    "goal_height": 1,
    "dof_pos_obs": 12,
    "dof_vel": 12,
    "dof_pos_target": 12,
    "phase_obs": 2,
    "phase_frequency": 1,
}
_SCALES = {
    "base_ang_vel": 0.3,
    "projected_gravity": 1.0,
    "time_since_trigger": 1.0,
    "goal_height": 1.0,
    "dof_pos_obs": [1.0472, 2.53075, 0.94247] * 4,
    "dof_vel": [2.0, 2.0, 4.0] * 4,
    "dof_pos_target": [0.2, 0.3, 0.3] * 4,
    "phase_obs": 1.0,
    "phase_frequency": 1.0,
}
_ACTIONS = frozenset({"trigger", "reset"})
_PARSED_AXES = frozenset({"Lx", "Ly", "Rx", "Ry"})
# Names parsed by UnitreeRemoteController; importing it would require the SDK.
_PARSED_BUTTONS = frozenset(
    {
        "L1",
        "L2",
        "R1",
        "R2",
        "A",
        "B",
        "X",
        "Y",
        "Up",
        "Down",
        "Left",
        "Right",
        "Select",
        "F1",
        "F3",
        "Start",
    }
)
_RESERVED_BUTTONS = frozenset({"A", "X", "F1", "Up", "Down", "Left", "Right"})


class Go2Jump(CustomConfig):
    """47-input jump interface for 100 Hz control with unfiltered residuals.

    The v0.3 candidate uses nominal PD gains of 30/2 in both domains.
    These hooks do not check sensor freshness, physical readiness or touchdown.
    No motor, SDK, handler or thread operations are performed here.

    On the first *observed* CUSTOM_CTRL entry (and observed reentry), release ALL
    mapped buttons and center the height axis, then explicitly press reset/rearm,
    release, and press trigger. Live mapping changes require the same sequence.
    Reset is operator permission, not physical support or an emergency stop.
    Observed mode exit disarms; the event timer still runs until operator reset.
    Hooks may not run during recovery/e-stop, so an exit/reentry entirely between
    calls is INVISIBLE. Reliable detection of all transitions requires a future
    controller change; these hooks alone cannot guarantee it. Firmware conflicts
    and button combinations are unverified. Do not operate hardware on this basis.

    The separate launcher holds L1+R1 to start and L2+R2 to stop deployment.
    Local cancellation/priority cannot suppress those one-second combinations.

    Current levels are sampled under the lowstate lock, then released before
    observation acquisition. Own observed edges ignore packet previous levels;
    pulses wholly between samples can be missed and are never replayed. Holds
    fire once. Raw left-stick forward/back edits pending height proportionally
    outside its deadzone, at up to 0.10 m/s, bounded to [0.45, 0.65] m. Sampled
    dt is capped at one control period; gaps never catch up. Height edits precede
    trigger latch; held reset suppresses height/trigger. Retriggers are not queued.

    validate_runtime(controller) is callable offline/pre-start but MainController
    does not call it before SDK/thread startup. Callback exceptions are caught
    by its thread infrastructure: a raised guard is NOT a hardware interlock.
    Updates and every dispatched observation piece validate. An empty obs_vector
    dispatches no pieces in the existing utility and cannot be guarded by this
    hook; callers must explicitly validate before startup. No cfg is modified.
    """

    CONTROL_HZ = 100
    KP = 30.0
    KD = 2.0
    EMA_ENABLED = False
    task_name = "go2jump"
    obs_vector = list(_OBS_SIZES)
    custom_obs_sizes = {
        "time_since_trigger": 1,
        "goal_height": 1,
        "phase_obs": 2,
        "phase_frequency": 1,
    }
    default_dof_pos = [0.0, 0.75, -1.5] * 4

    BUTTON_BINDINGS = {
        "trigger": "Start",
        "reset": "Select",
    }
    HEIGHT_AXIS = "Ly"
    HEIGHT_DEAD_ZONE = 0.15
    HEIGHT_RATE = 0.10

    class DeployScaling:
        base_ang_vel = 0.3
        projected_gravity = 1.0
        time_since_trigger = 1.0
        goal_height = 1.0
        dof_pos_obs = [1.0472, 2.53075, 0.94247] * 4
        dof_vel = [2.0, 2.0, 4.0] * 4
        dof_pos_target = [0.2, 0.3, 0.3] * 4
        phase_obs = 1.0
        phase_frequency = 1.0

    def validate_bindings(self):
        bindings = self.BUTTON_BINDINGS
        if set(bindings) != _ACTIONS:
            raise ValueError("BUTTON_BINDINGS must contain exactly trigger and reset")
        buttons = list(bindings.values())
        if any(not isinstance(button, str) for button in buttons):
            raise ValueError("BUTTON_BINDINGS values must be parsed button names")
        if len(set(buttons)) != 2:
            raise ValueError("BUTTON_BINDINGS buttons must be unique")
        if not set(buttons) <= _PARSED_BUTTONS:
            raise ValueError("BUTTON_BINDINGS contains unsupported button names")
        if set(buttons) & _RESERVED_BUTTONS:
            raise ValueError("BUTTON_BINDINGS conflicts with reserved global controls")
        if (
            not isinstance(self.HEIGHT_AXIS, str)
            or self.HEIGHT_AXIS not in _PARSED_AXES
        ):
            raise ValueError("HEIGHT_AXIS must be a parsed raw axis: Lx/Ly/Rx/Ry")
        if (
            not math.isfinite(self.HEIGHT_DEAD_ZONE)
            or not 0 <= self.HEIGHT_DEAD_ZONE < 1
        ):
            raise ValueError("HEIGHT_DEAD_ZONE must be finite and in [0, 1)")
        if not math.isfinite(self.HEIGHT_RATE) or not 0 < self.HEIGHT_RATE <= 0.10:
            raise ValueError("HEIGHT_RATE must be finite and in (0, 0.10] m/s")

    @staticmethod
    def _validate_goal(height):
        if not math.isfinite(height) or not 0.45 <= height <= 0.65:
            raise ValueError("goal height must be finite and in [0.45, 0.65] m")

    def set_pending_goal(self, controller, height):
        """Edit only the next goal; active/last goal changes only on trigger."""
        self._validate_goal(height)
        controller.jump_pending_goal_height = float(height)

    def get_custom_buffers_dict(self):
        self.validate_bindings()
        return {
            "jump_pending_goal_height": 0.55,
            "goal_height": 0.55,
            "time_since_trigger": -1.0,
            "jump_trigger_time": None,
            "jump_last_time": None,
            "jump_phase_origin": None,
            "phase": 0.0,
            "phase_frequency": 2.0,
            "jump_armed": False,
            "jump_was_custom": False,
            "jump_inputs_enabled": False,
            "jump_previous_levels": {},
            "jump_binding_snapshot": None,
        }

    def validate_runtime(self, controller):
        """Fail explicitly on contract mismatch; this does not certify hardware."""
        self.validate_bindings()
        cfg = controller.cfg
        for name, expected in {
            "ctrl_freq": self.CONTROL_HZ,
            "kp": self.KP,
            "kd": self.KD,
        }.items():
            value = getattr(cfg, name)
            if not math.isfinite(value) or not math.isclose(
                value, expected, rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError(f"go2jump requires {name}={expected}")
        if cfg.exp_moving_avg is not self.EMA_ENABLED:
            raise ValueError(
                f"{self.task_name} requires exp_moving_avg={self.EMA_ENABLED}"
            )
        if controller.kp_mult != 1.0 or controller.kd_mult != 1.0:
            raise ValueError("go2jump requires kp_mult=kd_mult=1")
        if cfg.task_name != self.task_name or cfg.custom_impl is not self:
            raise ValueError("go2jump requires its own shared DeployConfig")
        if cfg.obs_vector != list(_OBS_SIZES):
            raise ValueError("go2jump requires the exact actor observation order")
        if self.custom_obs_sizes != {
            name: _OBS_SIZES[name]
            for name in (
                "time_since_trigger",
                "goal_height",
                "phase_obs",
                "phase_frequency",
            )
        }:
            raise ValueError("go2jump custom observation sizes mismatch")
        if any(cfg.obs_sizes[name] != size for name, size in _OBS_SIZES.items()):
            raise ValueError("go2jump observation piece sizes mismatch")
        if cfg.obs_dim() != 47 or controller.obs_vec_size != 47:
            raise ValueError("go2jump requires 47 actor observations")
        nominal = torch.tensor([0.0, 0.75, -1.5] * 4)
        if cfg.default_dof_pos.shape != (12,) or not torch.equal(
            cfg.default_dof_pos, nominal
        ):
            raise ValueError("go2jump nominal posture mismatch")
        for name, expected in _SCALES.items():
            actual = torch.as_tensor(getattr(cfg.DeployScaling, name))
            reference = torch.as_tensor(expected)
            if actual.shape != reference.shape or not torch.equal(actual, reference):
                raise ValueError(f"go2jump scaling mismatch: {name}")
        self._validate_goal(controller.jump_pending_goal_height)
        self._validate_goal(controller.goal_height)
        if controller.phase_frequency != 2.0:
            raise ValueError("go2jump requires fixed 2 Hz (training range 1–3 Hz)")
        if not math.isfinite(controller.phase):
            raise ValueError("go2jump phase must be finite")
        elapsed = controller.time_since_trigger
        if not math.isfinite(elapsed) or (elapsed != -1.0 and elapsed < 0):
            raise ValueError("go2jump elapsed time must be -1 or finite nonnegative")
        for name in ("jump_trigger_time", "jump_last_time", "jump_phase_origin"):
            value = getattr(controller, name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite or None")
        last = controller.jump_last_time
        origin = controller.jump_phase_origin
        trigger = controller.jump_trigger_time
        if (last is None) != (origin is None):
            raise ValueError("go2jump oscillator origin/last time are inconsistent")
        if origin is not None and origin > last:
            raise ValueError("go2jump oscillator origin cannot exceed last time")
        if trigger is None:
            if elapsed != -1.0:
                raise ValueError("go2jump waiting timer must be -1")
        elif (
            last is None
            or trigger > last
            or not math.isclose(elapsed, last - trigger, rel_tol=1e-12, abs_tol=1e-12)
        ):
            raise ValueError("go2jump trigger timestamp/elapsed time are inconsistent")

    def _sample_actions(self, controller):
        # update_custom_buffers is called outside MainController's sensor locks.
        with controller.last_lowstate_msg_lock:
            levels = {}
            for action, button in self.BUTTON_BINDINGS.items():
                value = getattr(controller.remote_controller, button)[0]
                if value not in (0, 1):
                    raise ValueError(f"{button} current level must be 0 or 1")
                levels[action] = bool(value)
            custom = controller._state == State.CUSTOM_CTRL
            axis = getattr(controller.remote_controller, self.HEIGHT_AXIS)
            if not math.isfinite(axis) or not -1 <= axis <= 1:
                raise ValueError(
                    f"{self.HEIGHT_AXIS} raw axis must be finite in [-1, 1]"
                )
        return levels, custom, axis

    def _consume_sample(self, controller, levels, custom, axis):
        bindings = (
            dict(self.BUTTON_BINDINGS),
            self.HEIGHT_AXIS,
            self.HEIGHT_DEAD_ZONE,
            self.HEIGHT_RATE,
        )
        changed = controller.jump_binding_snapshot != bindings
        if changed or not custom or not controller.jump_was_custom:
            controller.jump_armed = False
            controller.jump_inputs_enabled = False
        controller.jump_binding_snapshot = bindings
        controller.jump_was_custom = custom

        if not custom or not controller.jump_inputs_enabled:
            # Neutral enables ONLY subsequent samples; entry/remap never edits.
            controller.jump_inputs_enabled = (
                custom
                and not any(levels.values())
                and abs(axis) <= self.HEIGHT_DEAD_ZONE
            )
            controller.jump_previous_levels = levels
            return set(), 0.0
        edges = {
            action
            for action, pressed in levels.items()
            if pressed and not controller.jump_previous_levels[action]
        }
        controller.jump_previous_levels = levels
        # Reset remains dominant while held; consume, never queue, a trigger
        # pressed during that hold without repeatedly resetting the event.
        if levels["reset"]:
            edges.discard("trigger")
            return edges, 0.0
        magnitude = max(0.0, abs(axis) - self.HEIGHT_DEAD_ZONE)
        height_input = math.copysign(magnitude / (1 - self.HEIGHT_DEAD_ZONE), axis)
        return edges, height_input

    def update_custom_buffers(self, main_controller, t):
        c = main_controller
        self.validate_runtime(c)
        if not math.isfinite(t):
            raise ValueError("go2jump time must be finite")
        if c.jump_last_time is not None and t < c.jump_last_time:
            raise ValueError("go2jump time must be monotonic nondecreasing")
        origin = t if c.jump_phase_origin is None else c.jump_phase_origin
        angle = 2 * math.pi * c.phase_frequency * (t - origin)
        if not math.isfinite(angle) or (
            c.jump_trigger_time is not None
            and not math.isfinite(t - c.jump_trigger_time)
        ):
            raise ValueError("go2jump elapsed time/phase overflow")
        # Validate the entire raw sample before any clock/input/event mutation.
        sample = self._sample_actions(c)
        dt = (
            0.0
            if c.jump_last_time is None
            else min(t - c.jump_last_time, 1.0 / c.cfg.ctrl_freq)
        )
        if c.jump_phase_origin is None:
            c.jump_phase_origin = t
        c.phase = angle % (2 * math.pi)
        c.jump_last_time = t
        actions, height_input = self._consume_sample(c, *sample)
        if height_input:
            self.set_pending_goal(
                c,
                min(
                    0.65,
                    max(
                        0.45,
                        c.jump_pending_goal_height
                        + height_input * self.HEIGHT_RATE * dt,
                    ),
                ),
            )
        if "reset" in actions:
            c.jump_trigger_time = None
            c.time_since_trigger = -1.0
            c.jump_armed = True
        elif "trigger" in actions and c.jump_armed and c.jump_trigger_time is None:
            c.goal_height = c.jump_pending_goal_height
            c.jump_trigger_time = t
            c.jump_armed = False
        if c.jump_trigger_time is not None:
            c.time_since_trigger = t - c.jump_trigger_time

    def get_custom_obs_pieces(self):
        # Guard built-ins too: direct msg_to_obs must not bypass validation by
        # reordering/removing the custom pieces. The utility calls this hook even
        # without update_custom_buffers. Empty-vector limitation is documented.
        pieces = {
            "base_ang_vel": deploy_utility._get_obs_base_ang_vel,
            "projected_gravity": deploy_utility._get_obs_projected_gravity,
            "commands": deploy_utility._get_obs_commands,
            "dof_pos_obs": deploy_utility._get_obs_dof_pos_obs,
            "dof_vel": deploy_utility._get_obs_dof_vel,
            "dof_accel": deploy_utility._get_obs_dof_accel,
            "dof_pos_target": deploy_utility._get_obs_dof_pos_target,
            "time_since_trigger": lambda c, msg: torch.tensor([c.time_since_trigger]),
            "goal_height": lambda c, msg: torch.tensor([c.goal_height]),
            "phase_obs": lambda c, msg: torch.tensor(
                [math.sin(c.phase), math.cos(c.phase)]
            ),
            "phase_frequency": lambda c, msg: torch.tensor([c.phase_frequency]),
        }

        def guarded(piece):
            def observation(controller, msg):
                self.validate_runtime(controller)
                return piece(controller, msg)

            return observation

        return {name: guarded(piece) for name, piece in pieces.items()}


class Go2JumpStandingReference(Go2Jump):
    """v0.5 uses the same actor and wireless interface with filtered actions."""

    task_name = "go2jump_standing_reference"
    EMA_ENABLED = True
    EMA_TAU = 0.095

    def validate_filter(self, cfg):
        alpha = -math.expm1(-1 / (self.CONTROL_HZ * self.EMA_TAU))
        if (
            cfg.exp_moving_avg is not True
            or not math.isclose(cfg.ema_time_const, self.EMA_TAU, rel_tol=1e-12)
            or not math.isclose(cfg.ema_smoothing_factor, alpha, rel_tol=1e-12)
        ):
            raise ValueError("v0.5 requires a 95 ms action EMA at 100 Hz")

    def validate_runtime(self, controller):
        super().validate_runtime(controller)
        self.validate_filter(controller.cfg)
