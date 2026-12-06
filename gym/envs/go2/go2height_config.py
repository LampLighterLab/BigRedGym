from gym.envs.go2.go2trot_config import Go2TrotCfg, Go2TrotRunnerCfg

GO2_LEGS = ("FL", "FR", "RL", "RR")


class Go2HeightCfg(Go2TrotCfg):
    """Go2Trot with an additional commanded base height."""

    class commands(Go2TrotCfg.commands):
        class ranges(Go2TrotCfg.commands.ranges):
            # Commanded base height [m], sampled uniformly at each resample.
            # Two-link leg kinematics, checked against the MuJoCo model: the
            # static nominal posture stands at 0.340 m; with the feet under
            # the hips the calf joint limits bound the base to 0.111-0.411 m,
            # and the base box (half-height 0.057 m) meets the ground at 0.057 m.
            # 0.15 m keeps 9 cm of base clearance and the reference calf angle
            # (-2.39 rad) inside its -2.72 rad limit, even with the gait's
            # 0.3 rad swing flexion. 0.38 m leaves the calves 0.2 rad short of
            # their -0.84 rad extension limit, so stance legs can still push.
            base_height = [0.15, 0.38]

    class asset(Go2TrotCfg.asset):
        class robot_layout(Go2TrotCfg.asset.robot_layout):
            dof_groups = {
                "thighs": [f"{leg}_thigh_joint" for leg in GO2_LEGS],
                "calves": [f"{leg}_calf_joint" for leg in GO2_LEGS],
            }

    class reward_settings(Go2TrotCfg.reward_settings):
        # Height error [m] equal to one normalized tracking unit.
        base_height_tracking_scale = 0.1
        # Sagittal leg geometry from go2.urdf. The gait reference posture is
        # moved to the commanded height with this two-link model.
        thigh_length = 0.213
        calf_length = 0.213
        foot_radius = 0.022

    class scaling(Go2TrotCfg.scaling):
        # Same scale as the measured base_height so both share one unit.
        base_height_command = Go2TrotCfg.scaling.base_height


class Go2HeightRunnerCfg(Go2TrotRunnerCfg):
    class actor(Go2TrotRunnerCfg.actor):
        # Measured base height stays privileged (critic only); the actor
        # infers it from joint positions and gravity on flat ground.
        obs = Go2TrotRunnerCfg.actor.obs + ["base_height_command"]

    class critic(Go2TrotRunnerCfg.critic):
        obs = Go2TrotRunnerCfg.critic.obs + ["base_height_command"]

        class reward(Go2TrotRunnerCfg.critic.reward):
            class weights(Go2TrotRunnerCfg.critic.reward.weights):
                tracking_base_height = 4.0
                # Its one-sided 0.4 m target lies above the whole command
                # range, so it would penalize every crouch.
                min_base_height = 0.0

    class runner(Go2TrotRunnerCfg.runner):
        experiment_name = "go2height"
