"""Go2 trot-scheduled locomotion for the left-right symmetry comparison.

Based on the go2trot task: the gait phase oscillator and the contact-schedule
rewards (trot_support, swing_contact) are kept, but the joint reference
trajectory reward (reference_traj) is off, so the policy chooses its own joint
coordination. The three methods share this task and differ only in the
algorithm:

    uv run --frozen scripts/train.py --task=go2trotsym --device=cuda:0 --headless \\
        --symmetry_mode={none,augment,mirror_loss} --seed=0 --run_name=<mode>_s0

Under the left-right mirror, a trot maps to itself shifted by half a gait
cycle, so the phase observation (sin, cos) mirrors to (-sin, -cos).
"""

from gym.envs.go2.go2trot_config import Go2TrotCfg, Go2TrotRunnerCfg


class Go2TrotSymCfg(Go2TrotCfg):
    class control(Go2TrotCfg.control):
        # Same clipping as go2sym (Go2 TargetClipAndLatencyMixin).
        clip_dof_pos_target = True
        # 0-1 control steps of delay at 50 Hz = 0-20 ms, as in go2sym.
        action_latency_steps_range = [0, 1]


class Go2TrotSymRunnerCfg(Go2TrotRunnerCfg):
    class critic(Go2TrotRunnerCfg.critic):
        class reward(Go2TrotRunnerCfg.critic.reward):
            class weights(Go2TrotRunnerCfg.critic.reward.weights):
                reference_traj = 0.0

    class algorithm(Go2TrotRunnerCfg.algorithm):
        symmetry_mode = "none"  # "none" | "augment" | "mirror_loss"
        mirror_loss_coef = 1.0  # used only by "mirror_loss"

    class runner(Go2TrotRunnerCfg.runner):
        experiment_name = "go2trotsym"
        algorithm_class_name = "PPO2Sym"
