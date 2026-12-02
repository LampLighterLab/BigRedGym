# AI-assisted: box-step task and runner configs built from BOXSTEP_PLAN.md and the
# config section of BOXSTEP_PROJECT_MAP.md. Reward weights and the velocity
# tracking width are provisional starting values, not decisions by the user.
# Built on Go2Cfg since 2026-11-20 (PR review); the values that used to come
# from Go2TrotCfg are now set here explicitly.
from gym.envs.go2.go2_config import BASE_HEIGHT_REF, Go2Cfg, Go2RunnerCfg

STANDING_HEIGHT_M = 0.30  # hip joint above the foot centres, decided 2026-11-10
FOOT_RADIUS_M = 0.022  # go2.urdf foot collision sphere


class Go2BoxStepCfg(Go2Cfg):
    class env(Go2Cfg.env):
        episode_length_s = 12  # about 2.3 boxes at 70 BPM (one box = 5.1 s)

    class init_state(Go2Cfg.init_state):
        # The reference supplies absolute joint angles, so the default posture
        # the policy's corrections are added to is zero.
        default_joint_angles = {"hip": 0.0, "thigh": 0.0, "calf": 0.0}
        # Robots reset in the standing pose (leg IK of the neutral feet). The hip
        # joints sit level with the base origin in go2.urdf, so the base starts
        # at the standing height plus the foot radius, feet touching the floor.
        pos = [0.0, 0.0, STANDING_HEIGHT_M + FOOT_RADIUS_M]
        reset_mode = "reset_to_basic"

    class boxstep:
        tempo_bpm_range = [70.0, 70.0]  # changed from 105 BPM on 2026-11-13
        # d [m]. Was 0.25-0.30: at kp 30 runs 2-7 covered only 6-48 % of the
        # forward/back steps even once the feet lifted cleanly (run 8).
        step_size_range = [0.18, 0.22]
        # sigma: one leg pair's swing as a fraction of the beat, so it scales
        # with the tempo (PR review). 0.2 s at 70 BPM, as before.
        swing_fraction = 0.2 * 70.0 / 60.0
        standing_height_m = STANDING_HEIGHT_M  # h
        swing_clearance_m = 0.06  # g_c, sideways (pace-paired) beats
        # g_c on forward and back beats: higher, because the front feet caught
        # the ground on a forward step on the real robot (2026-11-30).
        forward_back_clearance_m = 0.10
        # Gain compensation of the commanded foot targets (run 5). Played
        # open-loop at kp 30 the plain reference lifts the feet about 1 cm;
        # doubling the commanded lift and extending the stance legs 6 cm while
        # the other pair swings lifts them to the 10 cm target (the policy
        # balances). Rewards still score the uncompensated reference.
        command_lift_gain = 2.0
        stance_push_m = 0.06
        # AI-assisted: horizontal gain compensation (run 12). Commanded
        # horizontal foot offsets from neutral are scaled by this: at kp 30 the
        # body covered 2 cm of the 10 cm the reference moves it in the lead
        # swing of a forward beat (run Dec01_06-16-49_), and caught up while
        # all four feet were down. 1.5 (run Dec01_07-59-30_) made it worse:
        # with pace pairs the extra stance push yawed the body 5 deg and moved
        # it 5 cm sideways, 0 cm forward, in the lead swing. Off (1.0).
        # 1.3 with trot pairs (2026-12-01): the steps stop short because the
        # follow pair lands where the lagging body puts it (about 4 cm behind
        # the reference at touchdown in Dec01_21-37-53_), and the body ends
        # centred over the feet. 1.3 aims the swing foot about 3 cm further.
        # 1.3 (Dec01_22-18-19_) hopped: all feet off 7.4 %, back steps 50 %.
        # Off again (1.0); the policy places the feet instead (correction_size).
        command_step_gain = 1.0
        # AI-assisted: swing feet are commanded to reach their landing spot at
        # this fraction of the swing (phase lead), not at touchdown. At kp 30
        # Dec02_02-19-51_ landed them at about half the reference distance or
        # less on every beat (2026-12-01). 1.0 is off. 0.6 (Dec02_04-20-08_)
        # raised the forward/back lead-pair reach from 6.5/0 to 8.9/11.9 of
        # 16.2 cm (steps 68/81/79/83 %); 0.45 next.
        swing_reach_fraction = 0.45
        # AI-assisted: the swing foot is commanded back down by this fraction
        # of the swing (vertical phase lead). Dec02_04-20-08_ landed its lead
        # pairs at s = 0.36-0.38 of the beat instead of 0.23, so all four feet
        # were off while the follow pair lifted on time (2026-12-02). 0.7
        # (Dec02_06-10-26_) made it worse (all feet off 8.3 %) and cut the
        # swing reach (left lead pair 0.6 of 10.1 cm). Off (1.0).
        swing_lift_fraction = 1.0
        # Width of the exp(-(g_xy / width)^2) orientation reward, in
        # projected-gravity units (0.1 is about 6 deg of tilt), applied on
        # hold beats only (run 7).
        orientation_width = 0.1
        foot_radius_m = FOOT_RADIUS_M
        # Deploy-stack command path, reproduced in training (2026-11-30):
        # EMA on the policy's corrections with this time constant [s], and a
        # command delay drawn per episode from 0 to max_action_delay_s.
        action_filter_time_constant_s = 0.095
        max_action_delay_s = 0.02
        # End the episode past this pitch/roll [rad] (about 46 deg).
        termination_tilt_rad = 0.8
        # Width of the exp(-(err / width)^2) swing-height tracking reward [m].
        # Was 0.03: at kp 30 the feet start ~9 cm low and that width gave no
        # gradient (run Nov30_19-36-43_ never raised them).
        swing_height_width_m = 0.08
        # Provisional starting value (not decided by the user): width of the
        # exp(-|v_ref - v|^2 / width^2) body-velocity reward [m/s]. Reference
        # peak speed is about 1 m/s at d = 0.25 m, so 0.3 m/s is tighter than
        # go2trot's tracking_sigma = 0.25 (an effective width of 0.5 m/s).
        velocity_tracking_width = 0.3
        # Provisional: width of the exp(-(omega_z / width)^2) yaw-rate reward
        # [rad/s]. At 0.3, the 0.28 rad/s of run Nov13_02-15-31_ scores 0.42.
        yaw_rate_tracking_width = 0.3
        # Width of the exp(-|Δx - d·p·e|^2 / width^2) per-beat displacement
        # reward [m]. Was 0.10: run Dec01_00-52-45_ covered 2 cm of its 20 cm
        # forward steps, where 0.10 scores 0.04 and gives no gradient (the
        # back steps, near target, worked). 0.20 is about one step (run 9).
        displacement_tracking_width = 0.20
        # AI-assisted: narrow second kernel on the same displacement error [m].
        # Run Dec01_04-51-26_ (width 0.20 only) reached 54 % of the forward
        # step; 9 cm short, 0.20 still pays 0.82, so little pull is left near
        # the target. 0.07 pays 0.19 there and 1.0 on target (run 10).
        displacement_fine_width = 0.07
        # Provisional: width of the exp(-err^2 / width^2) stance-foot placement
        # reward [m]. Run Nov13_15-31-54_ had a 16 cm median error (scores 0.26
        # mean); the reference alone has 9 cm from joint lag (scores 0.42).
        foot_placement_width = 0.10
        # Width of the hold-pose reward [m]: feet back on their neutral spots
        # during the holds (user, 2026-12-01). 4 cm error pays 0.37.
        hold_pose_width = 0.04

    class control(Go2Cfg.control):
        # Matched to the deploy stack the TAs run (2026-11-30): kp 30, kd 2.
        # kd 2 is numerically unstable at a 100 Hz physics step, so physics
        # runs at 500 Hz (5 substeps per 100 Hz control step), as in the
        # reference Go1/Go2 stacks (200-500 Hz).
        stiffness = {"hip": 30.0, "thigh": 30.0, "calf": 30.0}
        damping = {"hip": 2.0, "thigh": 2.0, "calf": 2.0}
        ctrl_frequency = 100
        desired_sim_frequency = 500

    class asset(Go2Cfg.asset):
        # Head_upper and Head_lower are separate bodies from base on the Go2.
        # Run Nov10_21-15-58_ learned to rest its face on the floor at 40 deg
        # pitch because only base contact ended an episode.
        terminate_after_contacts_on = ["base", "Head"]
        # Thighs too: the collision reward counts every penalized body touching.
        penalize_contacts_on = ["calf", "thigh"]

    class push_robots(Go2Cfg.push_robots):
        toggle = False  # no pushes until the box works
        interval_s = 5

    class domain_randomization(Go2Cfg.domain_randomization):
        class startup(Go2Cfg.domain_randomization.startup):
            link_mass_scale_range = [0.9, 1.2]
            # AI-assisted: widened from Go2's [0.5, 1.0] (2026-12-02). The demo
            # floor is low-pile school carpet (rubber feet: about 0.8-1.2).
            # Dec02_10-28-06_ held its scores from 0.7 to 1.25 and lost the
            # sideways steps below 0.5, so keep 0.5 and cover carpet's top end.
            contact_friction_range = [0.5, 1.5]

        class episode(Go2Cfg.domain_randomization.episode):
            # Around the deploy gains (kp 30, kd 2).
            scale_ranges = {
                "p_gains": [0.85, 1.15],
                "d_gains": [0.75, 1.25],
            }

    class reward_settings(Go2Cfg.reward_settings):
        # Provisional starting value: vertical foot force that counts as contact
        # for touchdown counting, support reward and slip penalty [N]
        # (about 3 % of body weight).
        foot_contact_force_n = 5.0
        # Base height the min_base_height reward saturates at [m]: the reset
        # height. The reference-only run sagged to about 0.20 m with nothing
        # rewarding the body for staying up.
        base_height_target = STANDING_HEIGHT_M + FOOT_RADIUS_M

    class scaling(Go2Cfg.scaling):
        # Same scale as base_lin_vel so the critic sees both in the same units.
        reference_body_velocity = BASE_HEIGHT_REF
        beat_displacement = 0.3  # about one step [m]
        tempo_bpm = 100.0  # 70 BPM observed as 0.7


class Go2BoxStepRunnerCfg(Go2RunnerCfg):
    class actor(Go2RunnerCfg.actor):
        # 52 numbers. No velocity commands, no foot contacts. Timing inputs
        # (slimmed after PR review): the music clock (sin, cos of the beat),
        # the tempo, and which beat of the box it is (one-hot, 6).
        obs = [
            "base_ang_vel",
            "projected_gravity",
            "dof_pos_obs",
            "dof_vel",
            "dof_pos_target",
            "beat_clock_obs",
            "tempo_bpm",
            "beat_of_box_obs",
            "step_size",
        ]
        smooth_exploration = False
        # Lower starting exploration noise (was 1.0): with the deploy filter in
        # the loop each action moves the applied correction only 10 % per step,
        # and run Nov30_16-05-48_'s noise grew from 1.0 to 2.7 without learning.
        init_noise_std = 0.5

    class critic(Go2RunnerCfg.critic):
        obs = [
            "base_height",
            "base_lin_vel",
            "base_ang_vel",
            "projected_gravity",
            "dof_pos_obs",
            "dof_vel",
            "dof_pos_target",
            "beat_clock_obs",
            "tempo_bpm",
            "beat_of_box_obs",
            "step_size",
            "reference_body_velocity",
            "beat_displacement",
        ]
        normalize_obs = False

        class reward(Go2RunnerCfg.critic.reward):
            # Provisional starting values, modeled on Go2TrotRunnerCfg. None of
            # these weights has been decided by the user; review before training.
            class weights(Go2RunnerCfg.critic.reward.weights):
                # Off: no velocity commands in this task.
                tracking_lin_vel = 0.0
                # Kept from go2trot (same values unless noted).
                tracking_ang_vel = 2.0  # yaw rate target is zero
                lin_vel_z = 0.25  # go2trot has 0.0; the plan keeps this term
                # Hold beats only (run 7; zero on moving beats). Was 0.01 on
                # every beat: Nov30_22-11-34_ rocked at 0.46 rad/s through the
                # holds. 1.0 on every beat (run 6) hurt the stepping.
                ang_vel_xy = 1.0
                # Raised from go2trot's 1.0: at 1.0, 40 deg of pitch cost only
                # 0.8 and the policy traded it for velocity reward.
                orientation = 3.0
                torques = 5.0e-6
                # Hold the body at the standing height (go2trot has 0.0 here and
                # uses the height command instead; 1.5 is Go2RunnerCfg's value).
                min_base_height = 1.5
                action_rate = 0.25
                action_rate2 = 0.025
                # Pace schedule (same values as trot_support / swing_contact).
                # Raised from 0.625: run Nov13_01-15-36_ kneeled on its shins with
                # its feet down under 10% of the time. Raised from 2.0 (run 11):
                # with the narrow displacement kernel, run Dec01_05-36-50_
                # reached its corners by hopping (planted feet off 14.5 %, all
                # feet off 8.7 % of moving beats). 4.0 did not beat run 9
                # (runs 11-13); back to 2.0 (run 14 repeats run 9's settings).
                scheduled_support = 2.0
                # All four feet down after the swings of a moving beat (on top
                # of scheduled_support there), 2026-12-01. Off (0.0): the two
                # runs with it (Dec01_21-37-53_, Dec01_23-33-52_) did not beat
                # Dec01_20-54-28_, trained without it. Both were confounded
                # with other changes; 2.0 alone on the flight-penalty config
                # (2026-12-02): planted feet off is 6-8 % there. Alone
                # (Dec02_09-47-24_) it shortened every step (66/71/55/71 %) and
                # left planted feet off at 6.1 %. Off.
                rest_support = 0.0
                # Calf (shin/knee) ground contact, one point per calf body
                # touching (asset.penalize_contacts_on). Was unset, so 0.
                collision = 1.0
                swing_contact = 1.25
                # New box-step terms.
                tracking_body_velocity = 4.0  # as go2trot tracking_lin_vel
                # Body reaches each corner (run Nov13_02-32-57_ covered 19-67 %
                # of each step). Provisional.
                tracking_beat_displacement = 4.0
                # Narrow kernel on the same error (run 10). 4.0 with support 2.0
                # hopped (Dec01_05-36-50_); 4.0 with support 4.0 sat between
                # that and run 9 (Dec01_06-16-49_); 2.0 (Dec01_08-45-26_) was
                # worse than both. Off (run 14 repeats run 9's settings).
                # 2.0 again with the flight penalty (Dec02_08-51-39_): forward
                # 76 %, but planted feet off 8.1 % and holds 50/64. Off again.
                tracking_beat_displacement_fine = 0.0
                # Stance feet stay under their hips as the reference places them
                # (back-right foot dragged 20 cm behind in Nov13_15-31-54_).
                stance_foot_placement = 2.0
                # Swing feet follow the reference path horizontally (2026-12-01).
                swing_foot_placement = 2.0
                # No flight phase on moving beats (2026-12-02).
                flight = 3.0
                # Same standing pose at every hold (user, 2026-12-01).
                # 5.0 from 3.0 (2026-12-02): rear feet still settled 4-7 cm off.
                hold_pose = 5.0
                # Swing feet follow the reference lift (10 cm forward/back, 6 cm
                # sideways). Added after the real robot caught its front feet.
                # Raised from 2.0 with the wider kernel (run 3).
                swing_height_tracking = 4.0
                stance_foot_slip = 0.5
                # Raised from 0.5: run Nov13_18-25-51_ hopped after each step, all
                # four feet off the ground 15 % of the time they should be down.
                extra_touchdowns = 2.0
                # Raised from 0.1: run Nov13_01-51-32_ overrode the reference by
                # over 1 rad per joint and crouched with one leg tucked up.
                # Run 4 tried 0.5: the policy stood still instead of stepping.
                # Back to 2.0 with the gain-compensated reference (run 5).
                # 1.0 (2026-12-01): steps stop 15-20 % short because the feet
                # land where the lagging body puts them; a fixed command gain
                # hopped (Dec01_22-18-19_), so let the policy reach further.
                # 1.0 (Dec01_23-33-52_): left steps fell to 39 %; back to 2.0.
                correction_size = 2.0

    class algorithm(Go2RunnerCfg.algorithm):
        # Same PPO settings as Go2TrotRunnerCfg.
        gamma = 0.99
        lam = 0.95
        batch_size = 2**15
        max_gradient_steps = 24
        clip_param = 0.2
        learning_rate = 1.0e-3
        max_grad_norm = 1.0
        rollout_size = 2**16
        use_clipped_value_loss = True
        # Was 0.01 (std ran away), then 0.001 (std collapsed to 0.03 by
        # iteration 800 in Nov30_19-36-43_); 0.003 sits between.
        entropy_coef = 0.003
        schedule = "adaptive"
        desired_kl = 0.01
        lr_range = [2e-5, 1e-2]
        lr_ratio = 1.5

    class runner(Go2RunnerCfg.runner):
        experiment_name = "go2boxstep"
        max_iterations = 1000  # what our best runs used
