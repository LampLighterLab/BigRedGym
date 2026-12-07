from gym.envs.go2.go2_config import Go2Cfg, Go2RunnerCfg


class Go2SECfg(Go2Cfg):
    class env(Go2Cfg.env):
        episode_length_s = 10
        # * joint state history sampled at t - 0.02, t - 0.04, t - 0.06 s
        history_dt = 0.02
        history_length = 3

    class init_state(Go2Cfg.init_state):
        # * Ji et al. Table I initial-state noise (orientation as roll/pitch)
        dof_pos_range = {
            "hip": [-0.2, 0.2],
            "thigh": [0.46, 0.86],
            "calf": [-1.56, -1.16],
        }
        dof_vel_range = {
            "hip": [-2.5, 2.5],
            "thigh": [-2.5, 2.5],
            "calf": [-2.5, 2.5],
        }
        root_pos_range = [
            [0.0, 0.0],  # x
            [0.0, 0.0],  # y
            [0.40, 0.40],  # z
            [-0.2, 0.2],  # roll
            [-0.2, 0.2],  # pitch
            [-3.14, 3.14],  # yaw
        ]
        root_vel_range = [
            [-1.0, 1.0],  # x
            [-0.5, 0.5],  # y
            [-0.5, 0.5],  # z
            [-0.7, 0.7],  # roll
            [-0.7, 0.7],  # pitch
            [-0.7, 0.7],  # yaw
        ]
        # * probability a timed-out env continues from its final state
        continue_prob = 0.25

    class commands(Go2Cfg.commands):
        resampling_time = 5.0
        zero_command_prob = 0.1

        class ranges(Go2Cfg.commands.ranges):
            # * full range; the training curriculum narrows lin_vel_x
            lin_vel_x = [-1.75, 3.5]  # [m/s]
            lin_vel_y = 1.0  # [m/s]
            yaw_vel = 2.0  # [rad/s]

        class curriculum:
            # * eq. (1): v_max = v_start + v_gain / (1 + exp(-rate (it - mid)))
            # * paper: midpoint 1000, rate 0.002 over 2500 iterations of
            # * ~320k samples. Ours are 2**15 samples, so we compress to 1500
            # * iterations keeping the same shape (rate * midpoint = 2)
            toggle = True
            v_start = 1.0
            v_gain = 2.5
            rate = 0.0033
            midpoint = 600
            backward_ratio = 0.5

    class domain_randomization(Go2Cfg.domain_randomization):
        class startup(Go2Cfg.domain_randomization.startup):
            contact_friction_range = [0.4, 1.0]  # paper
            link_mass_scale_range = [0.9, 1.1]

        class episode(Go2Cfg.domain_randomization.episode):
            # * paper: Kp +-2 of 17, Kd +-0.1 of 0.4 (~+-12%, +-25%)
            scale_ranges = {
                "p_gains": [0.88, 1.12],
                "d_gains": [0.75, 1.25],
            }

    class asset(Go2Cfg.asset):
        foot_radius = 0.022  # [m] collision sphere radius in go2.urdf
        # * paper: episode ends on any body contact except knees and feet
        terminate_after_contacts_on = ["base", "Head", "hip", "thigh"]

    class reward_settings(Go2Cfg.reward_settings):
        contact_force_threshold = 1.0  # [N] foot counts as in contact above this
        foot_clearance_target = 0.09  # [m] paper's desired swing foot height
        # * swing_height penalty: each swing should peak at least this high
        swing_height_min = 0.06  # [m]
        # * paper uses 1.0; with our ~100x smaller sample budget the policy
        # * settled on standing still, so we use the Go2 default sharpness
        lin_vel_tracking_sigma = 0.25

    class scaling(Go2Cfg.scaling):
        dof_pos_error_history = 3 * Go2Cfg.scaling.dof_pos_target
        dof_vel_history = 3 * Go2Cfg.scaling.dof_vel


class Go2SEPaperCfg(Go2SECfg):
    """Env settings for the paper-reward task (go2_se_paper).

    The plain go2 task walks within 100 iterations, but every go2_se_paper
    run with the paper's initial-state noise, hip/thigh termination, 10 s
    episodes and 25% continuation froze into a crouch, so those revert to
    the Go2 defaults here.
    """

    class env(Go2SECfg.env):
        # * 3 s (Go2 default) to learn walking; 6 s once it walks, so a stop
        # * is followed by a few seconds of standing to learn to settle
        episode_length_s = 6

    class init_state(Go2SECfg.init_state):
        dof_pos_range = Go2Cfg.init_state.dof_pos_range
        dof_vel_range = Go2Cfg.init_state.dof_vel_range
        root_pos_range = Go2Cfg.init_state.root_pos_range
        root_vel_range = Go2Cfg.init_state.root_vel_range
        continue_prob = 0.0

    class asset(Go2SECfg.asset):
        terminate_after_contacts_on = Go2Cfg.asset.terminate_after_contacts_on

    class commands(Go2SECfg.commands):
        # * resampling at the 3 s episode length meant commands never changed
        # * mid-episode, so the policy never learned to stop from a walk (it
        # * fell 5 s after a stop with randomized gains). Resample halfway and
        # * make more commands zero.
        resampling_time = 2.0
        zero_command_prob = 0.15

        class curriculum(Go2SECfg.commands.curriculum):
            # * paper starts at ~1.0 m/s; at small commands standing still
            # * nearly ties walking (reward audit), so start wider
            v_start = 2.0
            v_gain = 1.5  # still ends at 3.5 m/s

    class reward_settings(Go2SECfg.reward_settings):
        # * paper: 1.0. With small early-curriculum commands, standing still
        # * kept ~78% of the tracking reward; 0.25 is the Go2 default
        lin_vel_tracking_sigma = 0.25

    class scaling(Go2SECfg.scaling):
        # * paper: q_des = q_nominal + 0.1 * a. At 0.1 exploration barely
        # * lifts a foot; the Go2 default (0.47-1.27) made exploration noise
        # * too costly under the smoothness penalties. Both runs froze.
        dof_pos_target = 12 * [0.25]


class Go2SEGo2EnvCfg(Go2SEPaperCfg):
    """Diagnostic: Go2-default env extras and action scale, for testing the
    estimator pipeline with the Go2 rewards (task go2_se_go2env)."""

    class scaling(Go2SEPaperCfg.scaling):
        dof_pos_target = Go2Cfg.scaling.dof_pos_target

    class commands(Go2SEPaperCfg.commands):
        # * plain go2 command distribution: no curriculum, no forced zeros
        zero_command_prob = 0.0

        class ranges(Go2Cfg.commands.ranges):
            pass

        class curriculum(Go2SEPaperCfg.commands.curriculum):
            toggle = False


# Proprioceptive observations, all available on hardware.
PROPRIO_OBS = [
    "base_ang_vel",
    "projected_gravity",
    "dof_pos_obs",
    "dof_vel",
    "dof_pos_history",  # last three joint targets (action history)
    "dof_pos_error_history",
    "dof_vel_history",
    "foot_pos_base",
]
SE_TARGETS = ["base_lin_vel", "foot_height", "foot_contact"]


class Go2SERunnerCfg(Go2RunnerCfg):
    runner_class_name = "EstimatorRunner"

    class actor(Go2RunnerCfg.actor):
        hidden_dims = [512, 256, 64]
        # * the estimator's outputs are appended to these by the runner
        obs = PROPRIO_OBS + ["commands"]
        normalize_obs = False
        smooth_exploration = False
        add_noise = True

        class noise(Go2RunnerCfg.actor.noise):
            # * gaussian std in physical units (divided by obs scale);
            # * the paper's larger uniform noise is left for Step 2 (DR)
            projected_gravity = 0.03
            dof_pos_history = 0.01
            dof_pos_error_history = 0.01
            dof_vel_history = 0.005
            foot_pos_base = 0.01  # [m]

    class critic(Go2RunnerCfg.critic):
        hidden_dims = [512, 256, 64]
        # * the critic is privileged: it sees the true estimator targets
        obs = (
            PROPRIO_OBS
            + ["commands", "base_height"]
            + SE_TARGETS
            + ["feet_air_time", "feet_stance_time"]
        )
        normalize_obs = False
        # * rewards: Go2 defaults (additive), inherited from Go2RunnerCfg.
        # * The paper's Table II rewards are in Go2SEPaperRunnerCfg; with our
        # * sample budget they converged to standing still.

    class state_estimator:
        obs = PROPRIO_OBS
        targets = SE_TARGETS
        # * trained with binary cross-entropy, sigmoid applied at prediction
        bce_targets = ["foot_contact"]
        hidden_dims = [256, 128]
        activation = "elu"
        learning_rate = 1.0e-3
        batch_size = 2**15
        max_gradient_steps = 10
        # * True: actor gets ground-truth targets instead of estimates
        # * (privileged baseline for comparing against the estimator)
        oracle = False

    class runner(Go2RunnerCfg.runner):
        experiment_name = "go2_se"
        max_iterations = 1500


class Go2SEOracleRunnerCfg(Go2SERunnerCfg):
    class state_estimator(Go2SERunnerCfg.state_estimator):
        oracle = True

    class runner(Go2SERunnerCfg.runner):
        experiment_name = "go2_se_oracle"


class Go2SEPaperRunnerCfg(Go2SERunnerCfg):
    """Ji et al. Table II rewards, r_tot = r_pos * exp(0.2 * r_neg).
    With ~2**15 samples/iteration this converged to standing still twice
    (paper uses ~320k samples/iteration); kept for Step 2."""

    class actor(Go2SERunnerCfg.actor):
        # * with the 0.25 action scale this is ~0.25 rad of noise
        init_noise_std = 1.0

    class critic(Go2SERunnerCfg.critic):
        class reward:
            # * Ji et al. Table II; r_tot = r_pos * exp(neg_scale * r_neg)
            neg_scale = 0.2
            # * Reward audit (walking go2 gait vs standing, scored on this
            # * reward): with the paper's multiplicative form standing wins
            # * 12-19x on the Go2, and still wins with recalibrated weights,
            # * because standing banks most of r_pos and every motion
            # * penalty scales it down. Additive (r_pos + 0.2 r_neg) with the
            # * recalibrated weights below makes walking win by ~37% at 1 m/s.
            combine = "additive"  # paper: "multiplicative"
            # * penalty curriculum (not in the paper): penalties ramp from 0
            # * to full strength so the policy finds a gait first
            neg_ramp_start = 0.0
            neg_ramp_iterations = 150

            class weights:  # r_pos terms
                lin_vel_exp = 3.0
                ang_vel_exp = 3.0
                air_time = 0.3

            class negative_weights:  # r_neg terms (paper coefficients)
                foot_slip = -0.08
                foot_clearance = -15.0
                orientation_angle = -3.0
                joint_torque = -6e-4
                joint_pos = -0.75
                joint_speed = -6e-4
                # * these three at 0.1x the paper: on the Go2 they dominated
                # * r_neg (-5.8, -4.0, -4.1 for a walking gait vs ~-3 for all
                # * other terms combined)
                joint_acc = -0.002  # paper: -0.02
                action_smoothness1 = -0.25  # paper: -2.5
                action_smoothness2 = -0.12  # paper: -1.2
                base_motion = -1.5
                # * softland4 (6200) dragged one diagonal pair (FR, RL at
                # * 1.4-2.6 cm lift, sliding 10-18 cm/s in contact) while
                # * the other pair stepped 6-9 cm; foot_clearance is summed
                # * over feet so the high pair covered for it.
                # * Small here: at -10/-30 they were ~10x all other penalties
                # * for the untrained policy (-6.5, -10.8 logged at it 10)
                # * and standing still avoids both; go2_se_jump_real raises them
                foot_drag = -1.5
                swing_height = -2.5
                # * scratch2: start the hips and the trot right; hardening
                # * fine-tunes ended with the rear feet 12-20 cm apart (~28 cm
                # * natural) and one diagonal hovering
                hip_pos = -2.0
                diagonal_balance = -3.0

            class termination_weight:
                # * one-off -10 (relative to per-step rewards ~6)
                termination = 10.0

    class runner(Go2SERunnerCfg.runner):
        experiment_name = "go2_se_paper"


# * ---------------------------------------------------------------------
# * Diagnostics (Go2 rewards, Go2 commands/env) to locate why go2_se runs
# * freeze while plain go2 walks. A: Go2SE env + plain runner + go2 obs.
# * B: EstimatorRunner (oracle) + full obs. C: plain runner + full obs.
# * ---------------------------------------------------------------------


class Go2DiagARunnerCfg(Go2RunnerCfg):
    class runner(Go2RunnerCfg.runner):
        experiment_name = "diag_a"


class Go2DiagBRunnerCfg(Go2SERunnerCfg):
    class state_estimator(Go2SERunnerCfg.state_estimator):
        oracle = True

    class runner(Go2SERunnerCfg.runner):
        experiment_name = "diag_b"


class Go2DiagCRunnerCfg(Go2RunnerCfg):
    class actor(Go2RunnerCfg.actor):
        hidden_dims = [512, 256, 64]
        obs = PROPRIO_OBS + ["commands"] + SE_TARGETS

    class critic(Go2RunnerCfg.critic):
        hidden_dims = [512, 256, 64]
        obs = Go2SERunnerCfg.critic.obs

    class runner(Go2RunnerCfg.runner):
        experiment_name = "diag_c"


# * ---------------------------------------------------------------------
# * Step 3: jump command (go2_se_jump / go2_se_jump_oracle). Warm-started
# * from a walking go2_se_paper checkpoint (scripts/warm_start_jump.py).
# * ---------------------------------------------------------------------


class Go2SEJumpCfg(Go2SEPaperCfg):
    class jump:
        duration = 0.6  # [s] jump window
        mean_interval = 3.0  # [s] mean time between random jumps
        cooldown = 1.5  # [s] after a window, before the next random jump
        max_takeoff_vel = 2.0  # [m/s] take-off reward is clipped here
        max_height = 0.3  # [m] height-gain reward is clipped here
        # * clip joint targets this far past the joint limits [rad], as the
        # * robot and go2_se_jump_real do (None: no clip)
        target_clip_beyond_limit = 1.0


class Go2SEJumpRunnerCfg(Go2SEPaperRunnerCfg):
    class actor(Go2SEPaperRunnerCfg.actor):
        obs = PROPRIO_OBS + ["commands", "jump_command"]

    class critic(Go2SEPaperRunnerCfg.critic):
        obs = Go2SEPaperRunnerCfg.critic.obs + ["jump_command"]

        class reward(Go2SEPaperRunnerCfg.critic.reward):
            # * the walking policy is already trained; no penalty ramp
            neg_ramp_iterations = 0

            class weights(Go2SEPaperRunnerCfg.critic.reward.weights):
                # * per step, comparable to lin_vel_exp = 3: take-off at
                # * ~1.5 m/s -> 3, airborne -> 2, 0.15 m gained -> 3
                jump_takeoff = 2.0
                jump_flight = 2.0
                jump_height = 20.0

            class negative_weights(Go2SEPaperRunnerCfg.critic.reward.negative_weights):
                # * scratch2: legs splayed sideways when jumping; hip_pos is
                # * not gated, so it also holds the hips during jumps
                hip_pos = -6.0  # walk stage: -2

    class runner(Go2SEPaperRunnerCfg.runner):
        experiment_name = "go2_se_jump"


class Go2SEJumpOracleRunnerCfg(Go2SEJumpRunnerCfg):
    class state_estimator(Go2SEJumpRunnerCfg.state_estimator):
        oracle = True

    class runner(Go2SEJumpRunnerCfg.runner):
        experiment_name = "go2_se_jump_oracle"


# * ---------------------------------------------------------------------
# * go2_se_jump_real: go2_se_jump hardened for running on the real Go2.
# * Same observations and networks, so it resumes from a go2_se_jump
# * checkpoint. Kept separate so the Step 3 comparison stays reproducible.
# * ---------------------------------------------------------------------


class Go2SEJumpRealCfg(Go2SEJumpCfg):
    class mujoco(Go2SEJumpCfg.mujoco):
        # * stiffer joint limits: with MuJoCo's default the knees went ~0.5 rad
        # * past their stop when a jump pushed them straight (the real Go2
        # * stops at the limit; hardware 2026-12-04); at 0.99 they touch down
        # * on the limit, as on hardware
        joint_limit_solimp = [0.99, 0.999, 0.001]

    class jump(Go2SEJumpCfg.jump):
        # * realistic Go2 jumps: reward height up to 0.3 m, penalize more
        # * (jump_overshoot); 5800 went past 0.4 m and fell more
        max_takeoff_vel = 1.5
        # * softland (2026-12-06): jumps had grown to 0.33-0.40 m; height is
        # * enough (target >= 8 in off the ground), so cap the reward and
        # * start the overshoot penalty at 0.27 m (~10.6 in body rise)
        max_height = 0.27  # was 0.3
        # * walking first: slightly fewer jumps than go2_se_jump (3 s)
        mean_interval = 4.0
        # * clipped (and its overshoot measured) by sim2real instead
        target_clip_beyond_limit = None

    class commands(Go2SEJumpCfg.commands):
        # * under the torque-speed curve even real1 cannot run past ~2 m/s;
        # * training on 2-3.5 m/s commands taught it to stand still for any
        # * fast command (2 m/s included), so cap at what is reachable
        zero_command_prob = 0.3  # real18: drift back to 0.24 m/s at 0.25 once faster gaits were trained

        class curriculum(Go2SEJumpCfg.commands.curriculum):
            # * adaptive (Go2SEJumpReal.update_command_curriculum): starts
            # * here and grows toward sim2real.v_max_final as speeds near the
            # * top are tracked; never drops below this
            # * a fresh go2_se_jump policy has never felt the torque-speed
            # * curve; start where it can track and let the curriculum widen
            v_start = 2.0  # real23 (fine-tune of a policy already at 3 m/s) used 3.0; real18-22 started at 2.3
            v_gain = 0.0

    class sim2real:
        # * applied target = a * previous + (1 - a) * current, a per episode
        latency_blend = [0.0, 0.8]
        # * share of joint speed/acc and action smoothness penalties kept on
        # * through the jump (0 = off); scratch3: legs flailed in the air
        jump_smooth_frac = 0.25
        # * fraction of max joint speed where motor torque starts to drop
        torque_speed_knee = 0.7  # real17: 0.5 capped running near 2 m/s
        # * friction is resampled every episode; this share of episodes is
        # * drawn from the slippery range, the rest from contact_friction_range
        slippery_prob = 0.4
        slippery_friction_range = [0.2, 0.4]
        # * forward commands are capped below this friction
        icy_friction = 0.4  # real11-13 at 0.3 still froze at 1.8+ m/s; real10 at 0.4 ran 2 m/s
        icy_max_vel_x = 1.0
        # * forward commands are clamped to this every step (training, play
        # * and teleop), so 2.0 gets extra samples and faster keys stay safe
        max_vel_x = 3.5  # paper top speed; real11-16 used 2.0
        # * adaptive speed curriculum: commands within curriculum_band of the
        # * top are watched; mean vx/cmd above curriculum_up widens the range
        # * by curriculum_step per iteration, below curriculum_down narrows it
        v_max_final = 3.8
        # * at speed: yaw command <= max_lat_acc / vx, and the sideways range
        # * shrinks by vy_shrink per m/s above 1 m/s (floor 30%)
        max_lat_acc = 3.0
        vy_shrink = 0.3
        curriculum_band = 0.3
        curriculum_up = 0.7  # real19: training tracking sat at 0.55-0.7 (turning, pushes, lag) while the clean eval tracked 2.5 m/s
        curriculum_down = 0.45
        curriculum_step = 0.02  # real23 fine-tune froze it (0.0); real18-22 used 0.02
        curriculum_min_samples = 200
        # * jumps (random and Up arrow) only start below this forward command
        max_jump_vel_x = 1.2
        # * joint targets are clipped this far [rad] past the URDF limits
        # * (go2_deploy clips the same); past the limit itself they are
        # * penalized (target_limit) except during the take-off
        target_clip_beyond_limit = 1.0
        # * soft landing: penalties after the first touchdown of a jump
        min_flight_s = 0.08  # [s] all feet off before a touchdown counts
        landing_s = 0.3  # [s] window after touchdown
        landing_knee_band = 0.35  # [rad] knee bend that counts as soft
        body_weight = 147.0  # [N] Go2 ~15 kg
        landing_force_free = 1.5  # [body weights] foot force allowed (softland: was 2.0)
        # * jump_low: base rise each jump should reach on grippy floors
        # * (0.22-0.25 m rise cleared 8.2-9.1 in at the feet at 2900)
        jump_min_height = 0.22  # [m]
        jump_low_min_friction = 0.5

    class push_robots(Go2SEJumpCfg.push_robots):
        toggle = True
        interval_s = 5
        max_push_vel_xy = 0.5

    class domain_randomization(Go2SEJumpCfg.domain_randomization):
        class startup(Go2SEJumpCfg.domain_randomization.startup):
            contact_friction_range = [0.2, 1.0]
            link_mass_scale_range = [0.85, 1.15]

        class episode(Go2SEJumpCfg.domain_randomization.episode):
            # * wide enough to include go2_deploy's defaults (kp 30 = 1.5x,
            # * kd 2 = 4x), which the 2026-12-04 hardware runs used
            scale_ranges = {
                "p_gains": [0.85, 1.6],
                "d_gains": [0.7, 4.4],
            }


class Go2SEJumpRealRunnerCfg(Go2SEJumpRunnerCfg):
    class actor(Go2SEJumpRunnerCfg.actor):
        class noise(Go2SEJumpRunnerCfg.actor.noise):
            # * closer to real IMU / encoder noise (physical units)
            base_ang_vel = 0.15
            projected_gravity = 0.05
            dof_pos_obs = 0.01
            dof_vel = 0.5
            dof_vel_history = 0.5
            foot_pos_base = 0.015

    class critic(Go2SEJumpRunnerCfg.critic):
        class reward(Go2SEJumpRunnerCfg.critic.reward):
            # * scratch3: ease penalties in (30% -> 100% over 200 its from the
            # * resume point) so the robot learns bent-knee landings while
            # * still jumping instead of learning to skip the jump
            neg_ramp_start = 0.3
            neg_ramp_iterations = 200
            class weights(Go2SEJumpRunnerCfg.critic.reward.weights):
                # * softland2 (2026-12-06): per jump the height (~+200) and
                # * flight (~+80) rewards outweighed the landing penalties
                # * (-20 to -60), so it kept jumping higher and landing hard;
                # * height was already enough, so scale them down
                # * softland3 (8 / 0.5) stopped jumping by iteration ~325
                # * 2026-12-07: hardening from a fresh jump policy (3100) lost
                # * height at 12/1, 20/2 and with jump_low (8-11 in -> 2-4 in
                # * within 300 its); fine-tuning softland4 (6200) instead
                jump_height = 12.0  # was 20, softland3 8
                jump_flight = 1.0  # was 2, softland3 0.5
                # * knees bent while falling toward touchdown, up to 3 per step
                # * 7700 already bent the knees in the air (prep ~130 per jump) and
                # * straightened them just before touchdown; landing_knee_extension
                # * now covers the fall, so this stays
                landing_prep = 3.0
                # * walking shuffled (1-3 cm foot lift, ~7 steps/s per foot):
                # * reward steady stepping more
                air_time = 1.0  # was 0.3

            class negative_weights(Go2SEJumpRunnerCfg.critic.reward.negative_weights):
                # * shuffling gait: swing feet ~2 cm vs the 9 cm target cost
                # * -0.35 per step against -1.4 joint_acc, -0.8 joint_pos, ...
                foot_clearance = -60.0  # was -15 (paper)
                # * feet sliding after touchdown (30-56 cm on mu 0.2), in m/s
                # * summed over feet in contact: 1 m/s -> 2 per step
                landing_slip = -10.0
                # * no flight by halfway through the jump window: 5 per step,
                # * ~-150 for a skipped jump (about a hard landing's penalties)
                # * scratch3 rebalance: -25 let the robot skip jumps once landings were penalized
                jump_no_flight = -80.0
                # * once per jump: half the height -> 0.5 x 1500 x 0.2 = 150.
                # * Guard for feetfix (6200 rises 0.29-0.36 m, so rarely fires)
                jump_low = -1500.0
                # * x0.2 in r_tot: 0.1 m over the cap costs 4 per step
                jump_overshoot = -400.0  # softland: was -200, too weak at 0.33-0.40 m
                # * level jumps; at -80 it logged -15/step (vs lin_vel_exp
                # * ~1.2), enough to stop jumping, so about orientation_angle's size
                # * scratch3: -25 made hardening shrink jumps (2-4 in from 7-8 in)
                jump_tilt = -8.0  # real5: -20 still lifted the back slightly
                # * rear lifting while the front stays down costs 1 per step
                jump_leg_balance = -7.0  # real5: was -5
                # * real6 still drifted 0.15 m/s standing: 0.15 m/s costs 1 per step
                stand_still = -45.0  # real14: drift crept 0.03 -> 0.11 m/s at -33
                # * hardware 2026-12-04 (stiff-legged landings): x0.2 in r_tot
                # * knees 4 rad past the limit (mean 1.3 rad) -> 2.6 per step
                target_limit = -10.0
                # * straight knees for 0.3 s after touchdown -> 3 per step
                # * hipland: feetfix2 7200 landed with straight knees (0 of 6 bent)
                # * scratch3 rebalance: -80 made landing cost more than skipping
                landing_knee_extension = -40.0  # softland4/feetfix: -40, softland -15
                # * 4x body weight at touchdown (hardware) -> 4 per step
                # * hipland: feetfix2 7200 landed at 3.6-6.7 bw (6200: 2.4-3.8)
                # * scratch3 rebalance: -50 made landing cost more than skipping
                landing_impact = -25.0  # softland4/feetfix: -25, softland -10
                # * 6200's gait at 1 m/s: raw drag 0.24, swing_height 0.075
                # * per step -> ~0.5 each per step (x0.2) vs lin_vel_exp ~2
                # * -10 logged -5.5 at it 200 (40% icy floors slide anyway),
                # * ~3x lin_vel_exp; -6 keeps it the largest gait penalty
                foot_drag = -6.0  # walk/jump stages: -1.5
                swing_height = -30.0  # walk/jump stages: -2.5
                # * feetfix 6600 at 1 m/s: FL/RR on the ground ~13%, FR/RL
                # * ~50% -> 0.37 raw -> ~1.1 per step (x0.2) vs lin_vel_exp 2
                diagonal_balance = -15.0
                # * 7200 standing: hips -0.39/+0.05/-0.07/+0.42 rad -> 0.33 raw
                # * -> 0.4 per step (x0.2); 6200's splay (1.6 raw) -> 1.9
                hip_pos = -12.0  # hipland: -6 left the walking stance 18-21 cm wide

    class algorithm(Go2SEJumpRunnerCfg.algorithm):
        # * fine-tuning: checkpoints 400 its apart swung 54/54 <-> 39/54
        # * jumps at desired_kl 0.01, so take smaller policy steps
        # * softland4: 0.01 so knee/foot habits can change (0.005 barely moved them)
        desired_kl = 0.01  # real23 fine-tune used 0.005; real17-22 used 0.01 to learn speed

    class runner(Go2SEJumpRunnerCfg.runner):
        experiment_name = "go2_se_jump_real"
        # * train only the critic first: its value loss spiked 0.08 -> 17
        # * on entering hardening and the shocked critic shrank the jumps
        critic_warmup_iterations = 50


class Go2SEJumpRealEarlyRunnerCfg(Go2SEJumpRealRunnerCfg):
    """First hardening phase for a fresh jump policy (go2_se_jump_real_early).

    From a fresh jump policy, the full hardening weights traded the jump
    for soft landings (8-11 in -> 2-4 in, 2026-12-07). softland (also from a
    fresh 3100) kept jumping with these weights; go2_se_jump_real follows."""

    class critic(Go2SEJumpRealRunnerCfg.critic):
        class reward(Go2SEJumpRealRunnerCfg.critic.reward):
            # * as trained for the 4900 policy: no penalty ramp in this stage
            neg_ramp_iterations = 0
            class weights(Go2SEJumpRealRunnerCfg.critic.reward.weights):
                jump_height = 20.0
                jump_flight = 2.0

            class negative_weights(
                Go2SEJumpRealRunnerCfg.critic.reward.negative_weights
            ):
                landing_impact = -10.0
                landing_knee_extension = -15.0
                jump_no_flight = -25.0  # as trained (go2_se_jump_real: -80)
                # * scratch3: hardening-size gait penalties (~40x the jump
                # * rewards) shrank jumps from 7-8 in to 2-4 in within 100 its;
                # * keep the jump-stage sizes here, go2_se_jump_real raises them
                foot_drag = -1.5
                swing_height = -2.5
                diagonal_balance = -3.0
                hip_pos = -6.0


# * scratch3: the clipped jump stalled near 6 in (needs >= 8 in); push take-off harder
class Go2SEJumpBoostRunnerCfg(Go2SEJumpRunnerCfg):
    class critic(Go2SEJumpRunnerCfg.critic):
        class reward(Go2SEJumpRunnerCfg.critic.reward):
            class weights(Go2SEJumpRunnerCfg.critic.reward.weights):
                jump_takeoff = 6.0  # was 2.0
                jump_height = 30.0  # was 20.0


# * ----------------------------------------------------------------------
# * go2_se_jump_full: the go2_se_jump_real policy trained from scratch in
# * one run (4000 iterations). The runner switches phases by iteration,
# * reusing each stage's own weights (walk = go2_se_paper, jump =
# * go2_se_jump, boost = go2_se_jump_boost, gentle and full hardening =
# * go2_se_jump_real_early / go2_se_jump_real); the env stays
# * Go2SEJumpReal and set_phase() switches jumps and sim-to-real gaps.
# * ----------------------------------------------------------------------


def _attrs(cls):
    return {k: getattr(cls, k) for k in dir(cls) if not k.startswith("_")}


def _rewards(runner_cfg):
    r = runner_cfg.critic.reward
    return _attrs(r.weights), _attrs(r.negative_weights)


# * env settings while training in plain simulation (walk, jump, boost):
# * go2_se_jump's values, sim-to-real gaps off
_SIM_ENV = {
    "jump.max_takeoff_vel": Go2SEJumpCfg.jump.max_takeoff_vel,
    "jump.max_height": Go2SEJumpCfg.jump.max_height,
    "jump.mean_interval": Go2SEJumpCfg.jump.mean_interval,
    # * go2_se_jump has no speed limit on jumps; with hardening's 1.2 m/s
    # * limit from the start, few robots were asked to jump and the jump
    # * phase learned 5-9x slower (first go2_se_jump_full run)
    "sim2real.max_jump_vel_x": 100.0,
    "sim2real.latency_blend": [0.0, 0.0],
    "sim2real.torque_speed_knee": 0.999,  # torque limit only at top speed
    "sim2real.slippery_prob": 0.0,
    "domain_randomization.startup.contact_friction_range": list(
        Go2SEJumpCfg.domain_randomization.startup.contact_friction_range
    ),
    "domain_randomization.episode.scale_ranges": dict(
        Go2SEJumpCfg.domain_randomization.episode.scale_ranges
    ),
    "push_robots.toggle": Go2SEJumpCfg.push_robots.toggle,
    "push_robots.interval_s": Go2SEJumpCfg.push_robots.interval_s,
    "commands.zero_command_prob": Go2SEJumpCfg.commands.zero_command_prob,
}
# * hardening: go2_se_jump_real's values
_REAL_ENV = {
    "jump.max_takeoff_vel": Go2SEJumpRealCfg.jump.max_takeoff_vel,
    "jump.max_height": Go2SEJumpRealCfg.jump.max_height,
    "jump.mean_interval": Go2SEJumpRealCfg.jump.mean_interval,
    "sim2real.max_jump_vel_x": Go2SEJumpRealCfg.sim2real.max_jump_vel_x,
    "sim2real.latency_blend": list(Go2SEJumpRealCfg.sim2real.latency_blend),
    "sim2real.torque_speed_knee": Go2SEJumpRealCfg.sim2real.torque_speed_knee,
    "sim2real.slippery_prob": Go2SEJumpRealCfg.sim2real.slippery_prob,
    "domain_randomization.startup.contact_friction_range": list(
        Go2SEJumpRealCfg.domain_randomization.startup.contact_friction_range
    ),
    "domain_randomization.episode.scale_ranges": dict(
        Go2SEJumpRealCfg.domain_randomization.episode.scale_ranges
    ),
    "push_robots.toggle": Go2SEJumpRealCfg.push_robots.toggle,
    "push_robots.interval_s": Go2SEJumpRealCfg.push_robots.interval_s,
    "commands.zero_command_prob": Go2SEJumpRealCfg.commands.zero_command_prob,
}


def _phase(name, start, runner_cfg, env, noise_cfg, critic_warmup=0, **extra):
    weights, negative = _rewards(runner_cfg)
    r = runner_cfg.critic.reward
    return dict(
        name=name,
        start=start,
        weights=weights,
        negative_weights=negative,
        neg_ramp_start=getattr(r, "neg_ramp_start", 1.0),
        neg_ramp_iterations=getattr(r, "neg_ramp_iterations", 0),
        noise=_attrs(noise_cfg.actor.noise),
        env=env,
        critic_warmup=critic_warmup,
        **extra,
    )


class Go2SEJumpFullCfg(Go2SEJumpRealCfg):
    pass


class Go2SEJumpFullRunnerCfg(Go2SEJumpRealRunnerCfg):
    class runner(Go2SEJumpRealRunnerCfg.runner):
        experiment_name = "go2_se_jump_full"
        max_iterations = 4000
        critic_warmup_iterations = 0  # per phase instead
        # * iteration ranges: walk 0-1300, jump 1300-3100, boost 3100-3400,
        # * gentle hardening 3400-3800, hardening 3800-4000. Each hardening
        # * phase starts with 50 critic-only iterations (entering hardening
        # * shocked the critic and shrank the jump, 2026-12-07)
        phases = [
            _phase("walk", 0, Go2SEPaperRunnerCfg, dict(_SIM_ENV, random_jumps=False),
                   Go2SEJumpRunnerCfg),
            _phase("jump", 1300, Go2SEJumpRunnerCfg, dict(_SIM_ENV, random_jumps=True),
                   Go2SEJumpRunnerCfg, critic_warmup=50),
            _phase("jump_boost", 3100, Go2SEJumpBoostRunnerCfg,
                   dict(_SIM_ENV, random_jumps=True), Go2SEJumpRunnerCfg),
            _phase("harden_gentle", 3400, Go2SEJumpRealEarlyRunnerCfg,
                   dict(_REAL_ENV, random_jumps=True), Go2SEJumpRealRunnerCfg,
                   critic_warmup=50),
            _phase("harden", 3800, Go2SEJumpRealRunnerCfg,
                   dict(_REAL_ENV, random_jumps=True), Go2SEJumpRealRunnerCfg,
                   critic_warmup=50),
        ]
