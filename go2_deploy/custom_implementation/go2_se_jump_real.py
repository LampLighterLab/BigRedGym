"""CustomConfig for go2_se_jump_real: Ji et al. 2022 concurrent state estimator
policy with a jump command, trained in BigRedGym (MAE 5110 project).

Written out by hand from the training run's snapshot
(logs/go2_se_jump_real/<run>/files/gym/envs/go2/go2_se_config.py,
go2_se.py, go2_se_jump.py); nothing from gym/envs is imported.

Actor input (166) = 150 proprioceptive values, commands, jump_command, and the
11 outputs of the state estimator MLP. The estimator is a second network saved
in the same checkpoint as the actor; it runs here, inside the
"state_estimate" observation piece, every control step.

Where the estimator weights come from (checked at startup, before the robot
is commanded):
  * --bundle <dir>: <dir>/se_estimator.pt. Write it on the PC after
    export_go2_policy.py with
        uv run --frozen python -m go2_deploy.custom_implementation.go2_se_jump_real \
            logs/policies/<name>
  * no bundle (tethered): the same checkpoint the actor is loaded from
    (newest run in logs/go2_se_jump_real/, its highest model_*.pt).

Jump: press Y on the remote. Only starts when the forward command is at most
1.2 m/s and no jump is in progress (same gate as in training).
"""

import json
import math
import sys
from pathlib import Path

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig
from go2_deploy.utility import deploy_utility

TASK_NAME = "go2_se_jump_real"
# * same policy trained from scratch in one run (go2_se_jump_full task)
FULL_TASK_NAME = "go2_se_jump_full"
ESTIMATOR_FILE = "se_estimator.pt"
REPO_ROOT = Path(__file__).resolve().parents[2]

# * training: 100 Hz control; histories sampled every 2 steps (0.02 s), 3 deep
DT = 0.01
HISTORY_STRIDE = 2
HISTORY_LENGTH = 3
RING_LENGTH = HISTORY_STRIDE * HISTORY_LENGTH + 1  # 7: now, t-1, ..., t-6
# * The error/velocity histories are picked by elapsed time (closest to
# * t - 0.02 k s), not by step count: the 2026-12-04 hardware runs looped at
# * 54-58 Hz, where "2 steps" was ~0.037 s, twice as old as in training.
HISTORY_DT = HISTORY_STRIDE * DT

# * joint-target clip, as Go2SEJumpReal._pre_decimation_step: URDF limits
# * (FL, FR, RL, RR; hip, thigh, calf) widened by TARGET_CLIP_BEYOND_LIMIT
# * (Go2SEJumpRealCfg.sim2real.target_clip_beyond_limit). Hardware
# * 2026-12-04: unclipped calf targets reached +4.9 rad (limit -0.84), which
# * held the knees on the mechanical stop through every landing.
_FRONT_LIMITS = [(-1.0472, 1.0472), (-1.5708, 3.4907), (-2.7227, -0.83776)]
_REAR_LIMITS = [(-1.0472, 1.0472), (-0.5236, 4.5379), (-2.7227, -0.83776)]
JOINT_LIMITS = 2 * _FRONT_LIMITS + 2 * _REAR_LIMITS
TARGET_CLIP_BEYOND_LIMIT = 1.0

# * jump window (Go2SEJumpCfg.jump.duration) and the speed gate
# * (Go2SEJumpRealCfg.sim2real.max_jump_vel_x)
JUMP_DURATION = 0.6
# * PD gains the policy was trained with (Go2Cfg.control); no action EMA
TRAIN_KP = 20.0
TRAIN_KD = 0.5
MAX_JUMP_VEL_X = 1.2

# * estimator: 150 -> 256 -> 128 -> 11, ELU. Outputs, in order:
# * base_lin_vel (3, divided by 0.4), foot_height (4, m), foot_contact (4,
# * logits -> sigmoid). Matches state_estimator.targets / bce_targets.
ESTIMATOR_DIMS = [150, 256, 128, 11]
CONTACT_SLICE = slice(7, 11)

# * Go2 leg kinematics from resources/robots/go2/urdf/go2.urdf
HIP_OFFSET_X = 0.1934
HIP_OFFSET_Y = 0.0465
THIGH_OFFSET_Y = 0.0955
THIGH_LENGTH = 0.213
CALF_LENGTH = 0.213
# * FL, FR, RL, RR: sign of x (front/rear) and y (left/right)
LEG_SIGNS = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]

_DOF_POS = 4 * [1.0472, 2.53075, 0.94247]  # Go2Cfg.scaling.dof_pos
_DOF_VEL = 4 * [2.0, 2.0, 4.0]  # Go2Cfg.scaling.dof_vel


def foot_positions_base(q):
    """Foot positions in the base frame (12: FL, FR, RL, RR; x, y, z each)
    from absolute joint angles q (12, QGym order). Same quantity as
    Go2SE.foot_pos_base in training (foot origin relative to the base)."""
    out = torch.zeros(12)
    for leg, (sx, sy) in enumerate(LEG_SIGNS):
        q1, q2, q3 = q[3 * leg], q[3 * leg + 1], q[3 * leg + 2]
        # * thigh frame: calf and foot links hang along -z, rotate about y
        x = -THIGH_LENGTH * torch.sin(q2) - CALF_LENGTH * torch.sin(q2 + q3)
        z = -THIGH_LENGTH * torch.cos(q2) - CALF_LENGTH * torch.cos(q2 + q3)
        y = sy * THIGH_OFFSET_Y
        # * hip rotates about x
        c1, s1 = torch.cos(q1), torch.sin(q1)
        out[3 * leg] = sx * HIP_OFFSET_X + x
        out[3 * leg + 1] = sy * HIP_OFFSET_Y + c1 * y - s1 * z
        out[3 * leg + 2] = s1 * y + c1 * z
    return out


def build_estimator(state_dict):
    layers = []
    for i, (n_in, n_out) in enumerate(zip(ESTIMATOR_DIMS[:-1], ESTIMATOR_DIMS[1:])):
        layers.append(torch.nn.Linear(n_in, n_out))
        if i < len(ESTIMATOR_DIMS) - 2:
            layers.append(torch.nn.ELU())
    net = torch.nn.Sequential(*layers)
    # * checkpoint keys are "NN.0.weight", ...; strip the "NN." prefix
    net.load_state_dict({k.removeprefix("NN."): v for k, v in state_dict.items()})
    return net.eval()


def _newest_checkpoint(run_dir):
    # * same rule as gym.utils.helpers.select_model(run_dir, -1)
    models = [p.name for p in Path(run_dir).iterdir() if "model" in p.name]
    if not models:
        raise FileNotFoundError(f"No model_*.pt in {run_dir}")
    models.sort(key=lambda m: "{0:0>15}".format(m))
    return Path(run_dir) / models[-1]


def _newest_run_dir(task_name=TASK_NAME):
    # * same rule as go2_deploy.rl_controller.resolve_run_dir(task, None)
    task_dir = REPO_ROOT / "logs" / task_name
    runs = [d for d in task_dir.iterdir() if d.is_dir() and any(d.glob("model_*.pt"))]
    if not runs:
        raise FileNotFoundError(f"No runs with a checkpoint in {task_dir}")
    return max(runs, key=lambda d: d.stat().st_ctime)


def _bundle_dir_from_argv():
    argv = sys.argv
    for i, arg in enumerate(argv):
        if arg == "--bundle" and i + 1 < len(argv):
            return Path(argv[i + 1])
        if arg.startswith("--bundle="):
            return Path(arg.split("=", 1)[1])
    return None


def load_estimator_state_dict(task_name=TASK_NAME):
    """(state_dict, source description). Raises if the weights can't be found,
    so deploy stops before it ever commands the robot."""
    bundle = _bundle_dir_from_argv()
    if bundle is not None:
        path = bundle / ESTIMATOR_FILE
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found. Write it with: python -m "
                f"go2_deploy.custom_implementation.go2_se_jump_real {bundle}"
            )
        saved = torch.load(path, map_location="cpu")
        with open(bundle / "deploy_meta.json") as f:
            sha = json.load(f)["policy_sha256"]
        if saved["policy_sha256"] != sha:
            raise ValueError(
                f"{path} was written for a different policy.pt; rewrite it"
            )
        return saved["estimator_state_dict"], f"{path} (from {saved['checkpoint']})"
    checkpoint = _newest_checkpoint(_newest_run_dir(task_name))
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return saved["estimator_state_dict"], str(checkpoint)


def write_bundle_estimator(bundle_dir):
    """PC side, after export_go2_policy.py: copy the estimator from the
    checkpoint the bundle's actor came from into the bundle."""
    bundle_dir = Path(bundle_dir)
    with open(bundle_dir / "deploy_meta.json") as f:
        meta = json.load(f)
    if meta["task_name"] not in (TASK_NAME, FULL_TASK_NAME):
        raise ValueError(f"bundle is for {meta['task_name']}, not {TASK_NAME} or {FULL_TASK_NAME}")
    checkpoint = _newest_checkpoint(meta["provenance"]["run_dir"])
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    build_estimator(saved["estimator_state_dict"])  # shape check
    out = bundle_dir / ESTIMATOR_FILE
    torch.save(
        {
            "estimator_state_dict": saved["estimator_state_dict"],
            "checkpoint": str(checkpoint),
            "policy_sha256": meta["policy_sha256"],
        },
        out,
    )
    print(f"Wrote {out} from {checkpoint}")


class Go2SEJumpReal(CustomConfig):
    task_name = TASK_NAME

    # * Go2SEJumpRunnerCfg.actor.obs (PROPRIO_OBS + commands + jump_command),
    # * then the estimator outputs the EstimatorRunner appends
    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_history",
        "dof_pos_error_history",
        "dof_vel_history",
        "foot_pos_base",
        "commands",
        "jump_command",
        "state_estimate",
    ]

    custom_obs_sizes = {
        "dof_pos_history": 36,  # last 3 joint targets (offsets, rad)
        "dof_pos_error_history": 36,  # target - q at t-2, t-4, t-6 steps
        "dof_vel_history": 36,  # dq at t-2, t-4, t-6 steps
        "foot_pos_base": 12,  # forward kinematics (m)
        "jump_command": 2,  # [active, time left / duration]
        "state_estimate": 11,  # estimator MLP output, already scaled
    }

    # * FL, FR, RL, RR; hip, thigh, calf (Go2Cfg.init_state.default_joint_angles)
    default_dof_pos = 4 * [0.0, 0.66, -1.36]

    class DeployScaling:
        # * the run's env scaling (Go2SEJumpRealCfg.scaling and parents).
        # * Pieces not listed (projected_gravity, dof_pos_history,
        # * foot_pos_base, jump_command, state_estimate) are unscaled (1.0).
        base_ang_vel = 0.3
        base_lin_vel = 0.4
        dof_vel = _DOF_VEL
        base_height = 0.3
        dof_pos = _DOF_POS
        dof_pos_obs = _DOF_POS
        # * action scale (Go2SEPaperCfg.scaling.dof_pos_target)
        dof_pos_target = 12 * [0.25]
        # * Go2SECfg.scaling: 3 x Go2Cfg's dof_pos_target (0.5 * dof_pos),
        # * not the 0.25 action scale above
        dof_pos_error_history = 3 * [0.5 * x for x in _DOF_POS]
        dof_vel_history = 3 * _DOF_VEL
        tau_ff = 4 * [23.7, 23.7, 45.43]
        commands = [3, 1, 3]

    # ------------------------------------------------------------------

    def get_custom_buffers_dict(self):
        state_dict, source = load_estimator_state_dict(self.task_name)
        print(f"[{self.task_name}] state estimator loaded from {source}")
        return {
            "se_estimator": build_estimator(state_dict),
            # * commanded joint targets (offsets): rows a_{t-1}, a_{t-2}, a_{t-3}
            "se_action_history": torch.zeros(HISTORY_LENGTH, 12),
            # * per control step, row 0 = now: target - q and dq
            "se_error_ring": torch.zeros(RING_LENGTH, 12),
            "se_vel_ring": torch.zeros(RING_LENGTH, 12),
            # * time of each ring row, and the rows nearest t - 0.02 k s
            "se_time_ring": torch.zeros(RING_LENGTH, dtype=torch.float64),
            "se_hist_idx": HISTORY_STRIDE * torch.arange(1, HISTORY_LENGTH + 1),
            "se_buffers_ready": False,
            "se_jump_timer": 100.0,  # s since the jump started; large = none
            "se_jump_last_t": None,
            "se_jump_button_prev": 0,
            "se_clip_installed": False,
        }

    def update_custom_buffers(self, main_controller, t):
        mc = main_controller
        if not mc.se_clip_installed:
            self._install_action_clip(mc)
        msg = mc.last_lowstate_msg
        if msg is None:
            return

        # * the target commanded last step, before deploy's EMA (training
        # * histories hold the commanded target, not the smoothed one)
        cmd_target = self._last_commanded_target(mc)
        q_obs = deploy_utility._get_obs_dof_pos_obs(mc, msg)  # q - default
        dq = deploy_utility._get_obs_dof_vel(mc, msg)
        error = cmd_target - q_obs

        if not mc.se_buffers_ready:
            self._warn_deploy_settings(mc.cfg)
            # * like a training reset: histories filled with the current state
            mc.se_action_history[:] = cmd_target
            mc.se_error_ring[:] = error
            mc.se_vel_ring[:] = dq
            mc.se_time_ring[:] = t
            mc.se_buffers_ready = True
        else:
            mc.se_action_history = torch.roll(mc.se_action_history, 1, dims=0)
            mc.se_action_history[0] = cmd_target
            mc.se_error_ring = torch.roll(mc.se_error_ring, 1, dims=0)
            mc.se_error_ring[0] = error
            mc.se_vel_ring = torch.roll(mc.se_vel_ring, 1, dims=0)
            mc.se_vel_ring[0] = dq
            mc.se_time_ring = torch.roll(mc.se_time_ring, 1, dims=0)
            mc.se_time_ring[0] = t
        # * rows (1 or older) closest to t - 0.02, t - 0.04, t - 0.06 s
        age = (t - mc.se_time_ring[1:]).float()
        want = HISTORY_DT * torch.arange(1, HISTORY_LENGTH + 1, dtype=torch.float32)
        mc.se_hist_idx = 1 + (age[None, :] - want[:, None]).abs().argmin(dim=1)

        # * jump: Y on the remote, rising edge
        if mc.se_jump_last_t is not None:
            mc.se_jump_timer += t - mc.se_jump_last_t
        mc.se_jump_last_t = t
        pressed = mc.remote_controller.Y[0]
        if pressed and not mc.se_jump_button_prev:
            slow = abs(mc.remote_controller.lin_vel_x) <= MAX_JUMP_VEL_X
            if slow and mc.se_jump_timer >= JUMP_DURATION:
                # * training's first obs after a trigger already has dt elapsed
                mc.se_jump_timer = DT
                print(f"[{TASK_NAME}] jump")
        mc.se_jump_button_prev = pressed

    @staticmethod
    def _warn_deploy_settings(cfg):
        # * trained with kp 20, kd 0.5 and no action EMA. In sim, deploy's
        # * defaults (kp 30, kd 2, EMA 0.095 s) fell within 4-8 s or capped
        # * running at ~1.7 m/s. Set them in deploy_config.py.
        problems = []
        if abs(cfg.kp - TRAIN_KP) > 1e-6:
            problems.append(f"kp {cfg.kp} (trained {TRAIN_KP})")
        if abs(cfg.kd - TRAIN_KD) > 1e-6:
            problems.append(f"kd {cfg.kd} (trained {TRAIN_KD})")
        if cfg.exp_moving_avg:
            problems.append("exp_moving_avg True (trained without it)")
        if problems:
            print(f"[{TASK_NAME}] WARNING deploy settings differ from training: "
                  + ", ".join(problems))

    def _install_action_clip(self, mc):
        """Clip the policy's joint targets as the training env does, without
        touching the shared main_controller: wrap this controller's
        rl_controller.act, which main_controller calls only in CUSTOM_CTRL
        (the policy's own steps). Hardware 2026-12-04: unclipped calf
        targets reached +4.9 rad and held the knees on the stop."""
        policy_act = mc.rl_controller.act

        def clipped_act(obs_vector):
            return self.clip_action(policy_act(obs_vector))

        mc.rl_controller.act = clipped_act
        mc.se_clip_installed = True

    def clip_action(self, action):
        """Clip joint targets (offsets, rad) as the training env does."""
        default = torch.tensor(self.default_dof_pos, dtype=action.dtype)
        limits = torch.tensor(JOINT_LIMITS, dtype=action.dtype)
        lower = limits[:, 0] - default - TARGET_CLIP_BEYOND_LIMIT
        upper = limits[:, 1] - default + TARGET_CLIP_BEYOND_LIMIT
        return torch.maximum(torch.minimum(action, upper), lower)

    @staticmethod
    def _last_commanded_target(mc):
        applied = mc.last_action[0]
        if not mc.cfg.exp_moving_avg:
            return applied.clone()
        # * undo the EMA: s0 = alpha * raw + (1 - alpha) * s1
        alpha = mc.cfg.ema_smoothing_factor
        return (applied - (1 - alpha) * mc.last_action[1]) / alpha

    def get_custom_obs_pieces(self):
        return {
            "dof_pos_history": self._obs_dof_pos_history,
            "dof_pos_error_history": self._obs_dof_pos_error_history,
            "dof_vel_history": self._obs_dof_vel_history,
            "foot_pos_base": self._obs_foot_pos_base,
            "jump_command": self._obs_jump_command,
            "state_estimate": self._obs_state_estimate,
        }

    # * observation pieces, unscaled (deploy divides by DeployScaling) ----

    @staticmethod
    def _obs_dof_pos_history(mc, msg):
        return mc.se_action_history.flatten().clone()

    @staticmethod
    def _obs_dof_pos_error_history(mc, msg):
        return mc.se_error_ring[mc.se_hist_idx].flatten()

    @staticmethod
    def _obs_dof_vel_history(mc, msg):
        return mc.se_vel_ring[mc.se_hist_idx].flatten()

    @staticmethod
    def _obs_foot_pos_base(mc, msg):
        q = deploy_utility._get_obs_dof_pos_obs(mc, msg) + mc.cfg.default_dof_pos
        return foot_positions_base(q)

    @staticmethod
    def _obs_jump_command(mc, msg):
        timer = mc.se_jump_timer
        if timer < JUMP_DURATION:
            return torch.tensor([1.0, 1.0 - timer / JUMP_DURATION])
        return torch.zeros(2)

    @classmethod
    def _obs_state_estimate(cls, mc, msg):
        # * estimator input: the first 8 obs pieces, scaled as the actor sees them
        pieces = {
            "base_ang_vel": deploy_utility._get_obs_base_ang_vel,
            "projected_gravity": deploy_utility._get_obs_projected_gravity,
            "dof_pos_obs": deploy_utility._get_obs_dof_pos_obs,
            "dof_vel": deploy_utility._get_obs_dof_vel,
            "dof_pos_history": cls._obs_dof_pos_history,
            "dof_pos_error_history": cls._obs_dof_pos_error_history,
            "dof_vel_history": cls._obs_dof_vel_history,
            "foot_pos_base": cls._obs_foot_pos_base,
        }
        se_obs = []
        for name, fn in pieces.items():
            scale = torch.tensor(getattr(mc.cfg.DeployScaling, name, 1.0))
            se_obs.append(fn(mc, msg) / scale)
        se_obs = torch.cat(se_obs).float()
        with torch.no_grad():
            estimate = mc.se_estimator(se_obs)
        estimate[CONTACT_SLICE] = torch.sigmoid(estimate[CONTACT_SLICE])
        # * same guard as EstimatorRunner.get_actor_inputs
        return estimate.nan_to_num(0.0).clamp(-100.0, 100.0)


class Go2SEJumpFull(Go2SEJumpReal):
    """go2_se_jump_full: the same observations, scaling, buffers and jump
    button; only the training differs (one run with a phase curriculum
    instead of chained go2_se_jump -> go2_se_jump_real stages)."""

    task_name = FULL_TASK_NAME


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(f"usage: python -m go2_deploy.custom_implementation.{TASK_NAME} <bundle_dir>")
    write_bundle_estimator(sys.argv[1])
