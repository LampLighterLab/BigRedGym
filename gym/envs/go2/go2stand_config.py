import math

from gym.envs.go2.go2_config import Go2Cfg, Go2RunnerCfg

# Nose-down handstand: the front feet support the robot and the trunk stands
# (nearly) vertical, so gravity expressed in the body frame points along +x.
#
# The posture is the one the released 67/100 handstand controller actually
# holds (capture_ppo_latest.pt on cm2233/handstand-deploy): its joint angles
# averaged over 23 successful seeds from t = 4 s, mirrored left/right. Front
# knees bent (calf -1.13 rad), front feet splayed outward (hips +/-0.11 rad,
# feet 0.282 m apart), rear legs folded (thigh 0.83, calf -1.44). The trunk
# pitch and base height are then SOLVED so that the front foot spheres touch
# the floor and the true centre of mass is over the front-foot contact line:
# 0.57 degrees past vertical, base 0.576 m. That solver, run on the previous
# straight-leg posture, reproduces its measured constants to 1-2 mm.
#
# Why not the straight-leg column used before: it put the calves 0.012 rad
# from their joint stop, so they could only bend, never extend -- one-sided
# authority on the joints that carry the robot -- and it put the centre of
# mass as high as it can go. The bent posture is held at the strict
# handstand gate by the released controller, and a real Go2 handstand looks
# like it: knees bent, rear legs folded.
#
# The equilibrium is balance-on-a-line, not a stable basin: the support polygon
# is the segment between the two front feet, so the pose is an inverted
# pendulum in pitch. Holding it is an active task -- a joint-space PD at this
# posture produces zero torque and the robot falls in under a second, at any
# stiffness (tested 30 to 250; above 60 the calf saturates its 45.4 Nm limit
# and higher gains are worse).
HANDSTAND_HEIGHT = 0.5760
# Trunk pitch about y: pi/2 is a vertical trunk; the solved posture leans
# 0.57 degrees past it, nose slightly behind the feet.
HANDSTAND_PITCH = 1.58078
# Gravity in the body frame at that pitch: (1, 0, 0) for a vertical trunk.
TARGET_PROJECTED_GRAVITY = [math.sin(HANDSTAND_PITCH), 0.0, -math.cos(HANDSTAND_PITCH)]

# Height of the whole-body centre of mass above the front-foot contact point:
# the pendulum length the reduced-order reward is built on.
#
# MEASURED at the solved posture (origin proxy over the front-foot origins);
# re-check with scripts/check_stand_init.py. Re-measure rather than re-derive
# if the posture or the URDF changes. The straight-leg posture read 0.5806.
#
# This is the *origin-proxy* centre of mass (see Go2Stand's docstring), which
# reads 12 mm above the true one here (true: 0.561 m above the contact
# plane, proxy 0.573). It belongs with the rewards that use the same proxy and must not be
# reused elsewhere.
HANDSTAND_COM_HEIGHT = 0.5495

# Reduced-order pendulum constants, for the curriculum (go2stand_curriculum.py).
#
# HANDSTAND_PENDULUM_LENGTH is NOT HANDSTAND_COM_HEIGHT and the two must not be
# swapped. The reward measures the centre of mass above the foot body ORIGIN,
# because that is where the support anchor sits. The pendulum pivots on the
# contact PLANE, one foot radius lower, so it is 22 mm longer. Using 0.5806
# here understates the goal energy.
#
# HANDSTAND_INERTIA is measured kinematically, not fitted from a fall: impose a
# unit rigid rotation about the contact line with the joints locked and read
# 2*KE off the mass matrix. Fitting a zero-action fall instead gives nonsense,
# because a position PD at this posture produces zero torque, so the legs sag
# 6.5 cm before the robot tips -- that trajectory is variable-length, not a
# rigid rotation, and I_eff = 2*KE/theta_dot^2 blows up while the motion is
# radial. Curriculum states ARE rigid rotations, so this is the right number
# for them.
#
# All four measured at the solved posture (straight-leg values in brackets):
# folding the rear legs brings their mass in, so the inertia about the
# contact line drops (6.48) and the pendulum shortens (0.6026).
HANDSTAND_MASS = 16.2764
HANDSTAND_PENDULUM_LENGTH = 0.57256
HANDSTAND_INERTIA = 5.7767
# Front-foot contact point, 17.8 mm behind the base origin in the solved pose
# (2.3 mm before).
HANDSTAND_PIVOT_X = -0.01780

# Curriculum schedule, generated rather than listed -- see
# HandstandPendulum.schedule. Starts where the policy already is: the old reset
# box (pitch +/-0.02 rad, rate +/-0.1 rad/s) is 0.019 J of potential plus
# 0.032 J of kinetic, so stage 0 at 0.05 J is the task already solved.
#
# Geometric growth keeps the early steps sub-degree, but unchecked it turns
# into 6 degree jumps at the top, so the lean step is capped. Together: 19
# stages, biggest energy jump 2.3 J and biggest lean jump 2.5 degrees, against
# 8.0 J and 8.9 degrees for plain doubling.
CURRICULUM_START_ENERGY = 0.05
CURRICULUM_RATIO = 1.5
CURRICULUM_MAX_LEAN_STEP = 0.0436  # 2.5 degrees

# The held posture (joint angles the robot actually sits at, PD sag included)
# and the PD targets that hold it at the course deploy's kp 30 (control.
# stiffness): action 0 commands the targets, and resets place the joints at
# the posture, so a reset starts at the PD equilibrium instead of sagging into
# it. Left hips are negative and right positive at the front (feet splayed
# out), the reverse at the rear.
#
# The targets were measured at kp 60 as (0.1084, -1.0070, -0.9869) front and
# (0.0273, 0.8458, -1.4358) rear. The static joint torques that hold the
# posture do not depend on the gain, so at kp 30 each target sits twice as
# far from the posture: target_30 = 2 target_60 - posture. The front calves
# now sag 0.29 rad under the robot's weight (8.6 Nm each).
FRONT_HIP, FRONT_THIGH, FRONT_CALF = 0.1094, -1.0050, -1.1306
REAR_HIP, REAR_THIGH, REAR_CALF = 0.0275, 0.8320, -1.4402
FRONT_HIP_TARGET, FRONT_THIGH_TARGET, FRONT_CALF_TARGET = 0.1074, -1.0090, -0.8432
REAR_HIP_TARGET, REAR_THIGH_TARGET, REAR_CALF_TARGET = 0.0271, 0.8596, -1.4314

# Reset jitter. Symmetric now: the calves sit 0.29 rad (front) and 0.60 rad
# (rear) inside their stop at -0.838, so there is room both ways.
CALF_JITTER = 0.03

# Foot collision sphere, from the URDF: <sphere radius="0.022"/> at
# <origin xyz="-0.002 0 0"/> relative to the foot link origin. Needed to find
# the contact point, which on flat ground sits directly below the sphere
# centre -- see Go2Stand._update_foot_slip.
FOOT_RADIUS = 0.022
FOOT_SPHERE_OFFSET = [-0.002, 0.0, 0.0]
# Metres per second past which a slip observation is clipped. Observations
# are not normalized in this task, so an unbounded spike reaches the network
# raw, and a crashing robot produces several m/s.
#
# Measured over a trained rollout, load-gated (see Go2Stand._update_foot_slip):
# 0.038 m/s mean, 0.085 at p90, 0.647 at p99, with 0.59% of samples reaching
# this clip. Those remaining clips are genuine -- a foot carrying weight and
# sliding at a metre per second. Before the gate the p99 sat exactly ON the
# clip, because an airborne foot was being reported as catastrophic slip.
FOOT_SLIP_MAX = 1.0


class Go2StandCfg(Go2Cfg):
    # Pinned, so a retrain on another machine starts from the same draw
    # (scripts/train.py honours a non-negative cfg seed; --seed overrides).
    # The same seed does NOT give a bit-identical run on different hardware
    # -- float order differs and PPO amplifies it -- so the reproducibility
    # check is that every seed passes the strict gate, not that one run
    # matches another number for number.
    seed = 1

    class env(Go2Cfg.env):
        # A hold, not a stride, and long enough to tell "just barely holds"
        # from "rock solid". The cap alone does not make the policy value a
        # longer hold -- see algorithm.discount_horizon.
        episode_length_s = 10

    class init_state(Go2Cfg.init_state):
        # Policy targets are offsets from this posture, so action = 0 holds the
        # handstand.
        default_joint_angles = {
            "FL_hip_joint": -FRONT_HIP_TARGET,
            "FR_hip_joint": FRONT_HIP_TARGET,
            "RL_hip_joint": REAR_HIP_TARGET,
            "RR_hip_joint": -REAR_HIP_TARGET,
            "FL_thigh_joint": FRONT_THIGH_TARGET,
            "FR_thigh_joint": FRONT_THIGH_TARGET,
            "FL_calf_joint": FRONT_CALF_TARGET,
            "FR_calf_joint": FRONT_CALF_TARGET,
            "RL_thigh_joint": REAR_THIGH_TARGET,
            "RR_thigh_joint": REAR_THIGH_TARGET,
            "RL_calf_joint": REAR_CALF_TARGET,
            "RR_calf_joint": REAR_CALF_TARGET,
        }

        # A/B: "reset_to_range" spawns from the fixed box below, the same
        # distribution the pre-curriculum run used; "reset_to_curriculum"
        # spawns from the energy manifold. Switch this line alone.
        #
        # That isolation test is DONE and the curriculum was exonerated.
        # Running it with the spawn fixed showed action_std diverging exactly
        # as it had with the curriculum on, which pointed at the real cause:
        # the drift termination ended episodes on state no observation
        # carried, so the critic could not fit the value function at all
        # (value loss 0.011 -> 3.761) and the policy was steered by the
        # entropy bonus rather than by reward. Giving the critic
        # foot_drift_obs fixed it -- value loss back to 0.027, action_std
        # contracting to 0.48, and the resulting policy beat the old
        # pre-curriculum baseline on attitude and drift in a third fewer
        # iterations.
        #
        # So the curriculum is back on, now against a critic that works. The
        # machinery no-ops under any other mode -- see Go2Stand._init_buffers
        # -- so this line is the whole switch.
        reset_mode = "reset_to_curriculum"
        pos = [0.0, 0.0, HANDSTAND_HEIGHT]
        # x,y,z,w. Pitch HANDSTAND_PITCH about y -- the handstand attitude,
        # which gives projected_gravity = TARGET_PROJECTED_GRAVITY. Needed because play.py overrides
        # reset_mode to "reset_to_basic", and that path reads pos/rot rather
        # than the ranges below; the inherited rot is level, so without this a
        # trained policy would be evaluated from a flat drop.
        rot = [
            0.0,
            math.sin(0.5 * HANDSTAND_PITCH),
            0.0,
            math.cos(0.5 * HANDSTAND_PITCH),
        ]

        # SUPERSEDED for the root by reset_to_curriculum, which samples the
        # lean and lean rate together from an energy manifold -- a correlated
        # distribution, with the base position a function of the lean, that
        # independent per-axis boxes cannot express. Kept because play.py
        # overrides reset_mode to "reset_to_basic", because
        # initialize_ranges_for_initial_conditions reads all four lists, and
        # because this box is the measurement stage 0 is sized against:
        # pitch +/-0.02 rad is 0.019 J and +/-0.1 rad/s is 0.032 J, so
        # CURRICULUM_START_ENERGY = 0.05 J is this same set.
        #
        # The dof lists below are NOT superseded -- reset_to_curriculum draws
        # the joint jitter from exactly these, the whole-body lean being a
        # rigid rotation that leaves the joints where they were.
        root_pos_range = [
            [0.0, 0.0],  # x
            [0.0, 0.0],  # y
            # One-sided: the pose is 0.5 mm off the kinematic ceiling, so
            # sampling above it would spawn the robot with its feet in the air.
            [HANDSTAND_HEIGHT - 0.010, HANDSTAND_HEIGHT],  # z
            [0.0, 0.0],  # roll
            [HANDSTAND_PITCH - 0.02, HANDSTAND_PITCH + 0.02],  # pitch [rad]
            [0.0, 0.0],  # yaw
        ]
        root_vel_range = [
            [-0.05, 0.05],  # x
            [-0.05, 0.05],  # y
            [-0.05, 0.05],  # z
            [-0.1, 0.1],  # roll
            [-0.1, 0.1],  # pitch
            [-0.1, 0.1],  # yaw
        ]
        # Centred on the held posture, not on the PD targets -- see the
        # posture constants above.
        dof_pos_range = {
            "FL_hip_joint": [-FRONT_HIP - 0.05, -FRONT_HIP + 0.05],
            "FR_hip_joint": [FRONT_HIP - 0.05, FRONT_HIP + 0.05],
            "RL_hip_joint": [REAR_HIP - 0.05, REAR_HIP + 0.05],
            "RR_hip_joint": [-REAR_HIP - 0.05, -REAR_HIP + 0.05],
            "FL_thigh_joint": [FRONT_THIGH - 0.05, FRONT_THIGH + 0.05],
            "FR_thigh_joint": [FRONT_THIGH - 0.05, FRONT_THIGH + 0.05],
            "FL_calf_joint": [FRONT_CALF - CALF_JITTER, FRONT_CALF + CALF_JITTER],
            "FR_calf_joint": [FRONT_CALF - CALF_JITTER, FRONT_CALF + CALF_JITTER],
            "RL_thigh_joint": [REAR_THIGH - 0.05, REAR_THIGH + 0.05],
            "RR_thigh_joint": [REAR_THIGH - 0.05, REAR_THIGH + 0.05],
            "RL_calf_joint": [REAR_CALF - CALF_JITTER, REAR_CALF + CALF_JITTER],
            "RR_calf_joint": [REAR_CALF - CALF_JITTER, REAR_CALF + CALF_JITTER],
        }
        dof_vel_range = {
            "hip": [-0.1, 0.1],
            "thigh": [-0.1, 0.1],
            "calf": [-0.1, 0.1],
        }

    class asset(Go2Cfg.asset):
        # Foot geometry, used to locate the contact point rather than by the
        # physics -- the backend takes its collision shapes from the URDF.
        foot_radius = FOOT_RADIUS
        foot_sphere_offset = FOOT_SPHERE_OFFSET
        foot_slip_max = FOOT_SLIP_MAX

    class control(Go2Cfg.control):
        # THE COURSE DEPLOY (go2_deploy, unmodified) fixes the loop the policy
        # runs in, so training reproduces it exactly:
        #   * 100 Hz (DeployConfig.ctrl_freq);
        #   * kp 30 / kd 2 on every joint (DeployConfig.kp, kd), position
        #     targets only -- no joint speed or torque feedforward;
        #   * an exponential moving average on the target offset,
        #     y = alpha u + (1 - alpha) y_prev, alpha = 1 - exp(-dt / 0.095 s)
        #     (DeployConfig.ema_time_const), and the policy observes y as
        #     dof_pos_target.
        #
        # Two legs carry the whole 16.3 kg (160 N) inverted; holding the
        # posture takes about 8.6 Nm per front calf (limit 45.4 Nm), which at
        # kp 30 is the 0.29 rad of sag the default targets above allow for.
        stiffness = {"hip": 30.0, "thigh": 30.0, "calf": 30.0}
        damping = {"hip": 2.0, "thigh": 2.0, "calf": 2.0}
        # Physics at 500 Hz (2 ms, five steps per action), each with its own
        # PD update -- the stand-in for the motor's own PD loop, which runs
        # far faster than the policy. The released handstand was trained and
        # validated at 2 ms; Go2's default of one 10 ms step per action is too
        # coarse for a contact-held balance.
        ctrl_frequency = 100
        desired_sim_frequency = 500
        # The deploy's moving average, applied in Go2Stand._pre_decimation_step
        # after the clip below: target = alpha * action + (1 - alpha) *
        # previous target. Its state is the previous target, which the actor
        # observes, so the policy stays Markov.
        ema_time_const = 0.095
        target_filter_alpha = -math.expm1(-(1.0 / ctrl_frequency) / ema_time_const)
        # The deploy has neither a slew limit nor a joint-range clamp on the
        # target, so neither does training. (The kp-30 front calf target sits
        # 5 mm inside the calf's stop, as a target -- the joint itself is
        # 0.29 rad away.)
        target_slew_fraction = None
        target_range_margin = None

        # Radians the PD target may sit from the default pose, clipped in
        # Go2Stand._pre_decimation_step -- and, identically, by the exported
        # policy itself (go2stand_kickup.py, BALANCE), since the deploy does
        # not clip. The actor is an UNSQUASHED Gaussian, so without this the
        # action is limited only by what the network happens to output: one
        # policy without it commanded 121 rad at p99 (twenty revolutions of a
        # joint that travels about two), driving joints to 173 rad/s and the
        # torque into its limit 89.5% of the time. 1.5 is 1.6x the worst a
        # good policy commanded, and it also bounds the actuation penalties.
        max_dof_pos_target = 1.5

    class domain_randomization(Go2Cfg.domain_randomization):
        class startup(Go2Cfg.domain_randomization.startup):
            # Widened from [0.8, 1.0] now that the pose holds (the previous
            # comment's plan). The released handstand lost 8 of 12 real-world
            # trials to a +/-10% friction change; the real floor is unknown.
            contact_friction_range = [0.6, 1.1]
            link_mass_scale_range = [0.95, 1.05]

        # Motor kp and kd are also scaled +/-10% per episode, inherited from
        # Go2Cfg (episode.scale_ranges).

    class sim2real:
        # Per-episode errors between the robot the policy THINKS it is
        # controlling and the one it is. Sized against the real-world sweep
        # of the released 67/100 controller, where each of these alone was
        # enough to fail a real handstand: 0.002 rad of attitude error (0/12),
        # 2 ms of command delay (0/12), +/-2% kp (2/12), 0.003 rad of joint
        # zero offset (1/12), 95-100% torque (1/12). A policy that has never
        # seen them will fall on hardware however well it holds in sim.
        #
        # They touch the ACTOR only -- through its measured observations
        # (projected_gravity_meas, dof_pos_meas) and through the actuators.
        # Rewards, terminations, the critic and the strict gate all read the
        # true state. False turns all of them off, for nominal evaluation.
        enabled = True
        # IMU attitude bias, radians, uniform per axis (roll and pitch). The
        # Go2's estimator is good to about a degree; 0.02 rad is 1.15 deg.
        attitude_bias = 0.02
        # Command latency, seconds, uniform per episode: the new PD target
        # takes effect this long into the control step, the previous one
        # holding until then (rounded to physics steps). Covers inference,
        # DDS transport and the motor driver. Measure the real pipeline and
        # make sure it sits inside this range. 20 ms: a real go2_deploy log
        # (INTERMEDIATE entry at kp 20) showed joints first moving 10-20 ms
        # after the first LowCmd. At most two control steps (20 ms at 100 Hz):
        # Go2Stand._compute_torques reaches back two targets, no further.
        max_command_delay = 0.020
        # Per-joint encoder zero offset, radians, uniform: the measured joint
        # angle AND the motor's own PD both see q + offset.
        joint_offset = 0.02
        # Motor strength: torque (after the limit) scaled by this per episode.
        motor_strength_range = [0.9, 1.05]

    class handover_starts:
        """Training episodes that start where the kick-up hands over -- see
        Go2Stand._init_handover_starts. Recorded through the course deploy by
        experiments/go2_kickup/handover_states.py; rerun it if the kick-up
        changes."""

        file = "go2stand_handover_states.json"
        # Share of each reset's non-exam envs. Exam envs keep the
        # curriculum's states, so promotion still means what it meant.
        fraction = 0.25
        # Recorded states to draw from, by the curriculum stage each belongs
        # to: the kick-up hands over at the first tick inside
        # kickup.handover_stage (10), so two stages either side of it --
        # earlier in the kick (11, 12) and later (8, 9).
        min_stage = 8
        max_stage = 12

    class kickup:
        """The kick-up the exported policy runs before the network takes
        over (gym/envs/go2/go2stand_kickup.py). Training never runs it: it
        lives only in the policy's forward(), which is what the deploy
        calls. Plan: gym/envs/go2/go2stand_kickup_plan.json."""

        # After A: ease from Unitree's stand into the plan's crouch over this
        # long (smoothstep, zero speed at both ends), then hold the crouch.
        stance_ramp_s = 2.0
        # B kicks once the ramp is this far behind AND the robot is still
        # and upright; pressed earlier, the kick waits for both.
        settle_s = 0.5
        still_body_rate = 0.3  # rad/s, gyro norm
        still_joint_speed = 0.5  # rad/s, every joint
        min_upright = 0.9  # -projected_gravity z
        # Pitch feedback during the swing, added to both front thigh
        # targets: radians per radian of pitch error and per rad/s of pitch
        # rate error against the plan, clipped to +/-max_correction. Tuned in
        # MuJoCo over 40 draws of the sim-to-real errors (sim2real below):
        # 3-4 / 0.5-0.6 all hand over inside stage 4 at the median and 11 at
        # worst; rate gains of 0.8 and above start to oscillate.
        pitch_gain = 3.5
        rate_gain = 0.5
        rear_pitch_gain = 0.0
        rear_rate_gain = 0.0
        max_correction = 0.6
        # Hand-over to the network, checked every tick after lift-off: the
        # state is inside a curriculum stage it reached; or, once the plan is
        # within near_handstand (rad) of the handstand pitch, the state has
        # got worsen_stages stages worse than the best it reached (the kick
        # is past its best moment); or the plan ended grace_s ago.
        #
        # FIXED, not the stage training reached. It used to be that, on the
        # argument that the network can only catch what the curriculum showed
        # it -- but the curriculum never shows it a hand-over at all (legs at
        # the pose, targets at rest), handover_starts does, and tying the two
        # meant a run that reached a LOWER stage handed over LATER, into the
        # roughest part of the kick. Measured through the course deploy on
        # Dec06_21-01-05_ @ 3000 (curriculum stage 6), nominal / 10
        # sim-to-real draws staying up:
        #     stage  6: fell         4/10      stage 11: 8.3 s of 10   7/10
        #     stage  8: 9.5 s of 10  4/10      stage 12: 6.6 s of 10   7/10
        #     stage 10: 10.0 s of 10 7/10
        handover_stage = 10
        worsen_stages = 2
        near_handstand = 0.2
        grace_s = 0.25
        # Tipped this far (rad) from the handstand attitude in BALANCE: the
        # policy stops driving the joints and lets the motors damp.
        fall_tilt = 0.6

    class termination:
        # Radians of attitude error past which the fall is unrecoverable. The
        # zero-action trace crosses 0.3 rad while still roughly upright and
        # reaches 1.414 rad lying flat, so 0.6 ends the episode without cutting
        # off recovery attempts. A sample-efficiency gate, deliberately far
        # looser than _reward_balance_attitude, which is what holds the pose.
        max_attitude_error = 0.6

        # Metres a support foot may travel from where the handstand SETTLED
        # before the episode ends. Walking is not a handstand, and pricing it
        # was not enough: the policy that trained without this held 1.2 deg of
        # lean and perfect balance while covering 57 cm from a motionless
        # start, because surviving paid far more than the drift term cost.
        #
        # Safe only because the anchor latches -- see Go2Stand._settle_drift.
        # Until the robot is upright the anchor follows its feet, so drift
        # reads ~0 and this cannot fire; stepping to recover from a 29 deg
        # spawn is never fatal. The two are a pair, and this threshold alone
        # would starve exactly the recovery the curriculum exists to teach.
        #
        # Sized on the MAX of a good policy, not its median. Replaying the two
        # measured policies over 153k env-steps each: the good one (iteration
        # 1450) runs 4.7 cm median, 8.7 cm p90 -- but 18.8 cm at its worst.
        # The walker runs 57 cm median, 85 cm max. A 0.20 m limit would have
        # left the good policy only 6% of headroom and clipped its tail
        # excursions for nothing; 0.30 gives it 1.6x its observed worst case
        # while still ending the walker's episodes in well under a second.
        max_foot_drift = 0.30

        # Radians: an episode ends once a joint stays closer than this to its
        # stop -- see Go2Stand._check_terminations_and_timeouts. Inside
        # strict_gate.joint_range_margin (0.05), so the penalty still grades
        # the approach; MuJoCo's soft limits let a joint pressed on its stop
        # read a hair inside it, hence not 0.
        min_joint_clearance = 0.01
        # ...for longer than this many seconds without a break -- see the env.
        max_stop_s = 0.25

        # Metres: an episode ends once the centre of mass is this low above
        # the support feet -- see Go2Stand._check_terminations_and_timeouts.
        # (Also ended: any non-foot contact, at strict_gate's threshold.)
        min_com_height = 0.42

    class strict_gate:
        # The strict handstand gate the maneuver is graded on
        # (handstand_replay.strict_balance), mirrored in the env so training
        # can see it. The fast conditions are checked on EVERY physics step,
        # as the grader does, and a single failing step breaks a hold; the
        # slow ones (pose, heights, support) once per control step.
        #
        # Fast, per physics step:
        max_body_rate = 0.5  # rad/s, trunk angular speed
        max_front_slip = 0.05  # m/s, loaded front-foot contact sliding
        min_front_load = 0.05  # fraction of body weight, EACH front foot
        max_rear_load = 0.02  # fraction of body weight, each rear foot
        max_front_force = 4.0  # total front force / body weight
        # Newtons on any non-foot body that counts as an illegal contact.
        contact_force_threshold = 1.0
        # Slow, per control step:
        max_orientation = math.radians(10.0)  # full rotation from the pose
        min_rear_clearance = 0.10  # m, rear foot sphere bottom above ground
        base_height = 0.57  # m, +/- height_window
        # m, +/- height_window. Read off the origin-proxy centre of mass,
        # which sits 12 mm above the true one at the pose (0.573 vs 0.561):
        # well inside the window, so not corrected.
        com_height = 0.56
        height_window = 0.06
        max_com_speed = 0.25  # m/s
        max_support_error = 0.04  # m, centre of mass from the foot segment
        # The three gate_* penalties are -log1p(excess) with the excess, in
        # thresholds past the limit, clamped here: 3 is 2 rad/s of body rate
        # or 0.2 m/s of slip, well into a fall. Bounds each at -1.386, which
        # balance_alive is budgeted against.
        hinge_clamp = 3.0
        # Radians from a joint stop at which gate_joint_range starts to
        # charge; -1 at the stop. Matches control.target_range_margin.
        joint_range_margin = 0.05

    class curriculum:
        # Stage energies, from HandstandPendulum.schedule -- see the
        # CURRICULUM_* constants above for why these three values.
        start_energy = CURRICULUM_START_ENERGY
        ratio = CURRICULUM_RATIO
        max_lean_step = CURRICULUM_MAX_LEAN_STEP

        # Advancement, by periodic REVIEW rather than a running average. A
        # review fires once the window holds both enough episodes and enough
        # elapsed time, scores them, and clears. Success is
        # timed_out & ~terminated: the flags are not mutually exclusive, so
        # gating on the timeout alone scores falls that happen to coincide
        # with the horizon as successes.
        #
        # A window closes when this fraction of the envs have each reported
        # ONE trial at the current stage. Counting envs rather than episodes is
        # not a detail -- it is what makes the rate an unbiased estimate.
        #
        # Episode length correlates with outcome by construction: a fall
        # resolves in well under a second, a hold takes the full 10 s. So a
        # window of "the first N episodes to finish" over-samples failures by
        # roughly the ratio of those durations, and a failing env can report
        # twenty times while a succeeding one reports once. Measured on a
        # policy with a true 90% success rate, such a window reads 0.68 in the
        # steady state and 0.40 on the first review after a stage change --
        # which would demote a perfectly competent policy. One trial per env
        # removes the bias entirely.
        #
        # 1.0, not "most of them". Closing early truncates the sample at
        # whichever envs report first, and those are the FAST ones -- failures
        # -- so any fraction below 1.0 reintroduces the same bias in miniature:
        # at 0.9 a true 30% policy reads 0.20. There are no stragglers to guard
        # against, because timed_out fires at max_episode_length and so every
        # env is guaranteed to report within two horizons.
        review_fraction = 1.0
        # Control steps a window must also span, which is what actually paces
        # the curriculum: episodes alone can arrive in a burst from envs whose
        # episode phases have synchronised, and 150 episodes from one cohort
        # are 150 samples of a single policy snapshot. common_step_counter is
        # the only clock the env has.
        #
        # CONVERSION, which moves if rollout_size or the actor frequency moves:
        # steps per iteration = num_steps_per_env * n_policy_steps = 20 * 1,
        # so 80 steps is 4 iterations (0.8 s of simulated time at 100 Hz).
        #
        # This floor is a guard, not the pacer, and it is worth knowing what
        # the pacer is. A window needs EVERY env to finish an episode begun
        # after the window opened; an env that reset just before it must first
        # run out the episode already in flight, so the bound is two horizons
        # -- 800 control steps at 40 Hz, 100 iterations -- and waiting for all
        # of them means always paying it. (Measured at 250 iterations per
        # promotion at 100 Hz, where a horizon was 1000 steps.)
        # That latency is a property of episode_length_s, not a tunable, and
        # it is what runner.max_iterations is sized against.
        min_review_steps = 80
        # Promote on sustained success, demote on sustained failure. The gap
        # between the two IS the anti-oscillation mechanism: a policy holding
        # 0.6 sits in the dead band and the stage does not move.
        promote_rate = 0.8
        demote_rate = 0.4
        # Surviving the horizon is NOT success on its own -- that is the
        # criterion that promoted a leaning policy through fifteen stages. The
        # episode must also have HELD the handstand: mean attitude error over
        # the scored span, in chord units, at most this. 0.15 is 8.6 degrees
        # of time-averaged tilt; the policy measured at a steady 15 degree
        # lean reads 0.26 and fails.
        #
        # Averaged over the TAIL of the episode, not all of it. The robot
        # spawns at the stage's lean cap -- 21 degrees at stage 13, 34 at
        # stage 18 -- so a whole-episode mean charges every stage for its own
        # spawn transient, and charges the hard stages most. The tail is
        # stage-independent and asks the right question: a recovery that takes
        # five seconds is not a handstand.
        # 0.015. The history here is a bar that was first far too loose and
        # then slightly too tight, and both failures look the same in the log
        # -- the window rate stops tracking competence -- so read the SPREAD,
        # not the level.
        #
        # At 0.15 it never bound: measured across a full run it ran 0.006 to
        # 0.052, three to twenty-four times inside the threshold, so success
        # meant "survived the horizon" alone and the curriculum promoted ten
        # stages back to back while the policy degraded.
        #
        # 0.01 was calibrated on that same run, where a healthy policy held
        # 0.0065 and a failing one 0.018+. That calibration did not survive
        # re-enabling com_height: with a second objective competing for
        # capacity the converged policy sits at 0.0105 instead, so the bar
        # landed exactly ON the operating point. Measured deterministically at
        # a fixed stage 1, four checkpoints 250 iterations apart read 0.62,
        # 0.67, 0.48 and 0.75 degrees against a 0.57 degree bar, and their
        # window rates were 10%, 17%, 94% and 2%. The gate had become a coin
        # flip on checkpoint jitter.
        #
        # 0.015 is 0.86 degrees -- about 40% of headroom over the converged
        # 0.6, enough that a review measures the policy rather than the noise.
        # It can afford that because the bar is NO LONGER THE CROUCH GUARD:
        # com_height prices the crouch directly and upstream, at -0.43 by
        # 0.324 m, which is what this threshold was being stretched to catch
        # indirectly. It still rejects the failure mode it was introduced for
        # by 17x -- the motionless 15 degree lean reads 0.26 chord.
        #
        # If it needs tightening again, tighten attitude_tolerance or raise
        # balance_attitude first and let the policy get better, rather than
        # moving the bar down onto wherever it already sits.
        #
        # 0.03 since the attitude tolerance doubled (0.0872 -> 0.1743, 5 to 10
        # degrees, the strict gate's limit) with the bent-leg posture. A looser
        # tolerance lets the policy settle proportionally further from the
        # target, so the bar scales with it -- the same 0.17 of a tolerance as
        # 0.015 was -- or it would land on the operating point again. 0.03 is
        # 1.7 degrees of mean tail lean and still rejects the motionless 15
        # degree lean (0.26 chord) by 9x. Re-read the spread on the first run.
        #
        # 0.05 since sim2real (2026-12-03). The policy balances the attitude
        # its IMU REPORTS, and the episode's IMU bias (up to 0.02 rad) tilts
        # the true one by up to 0.02 chord, leaving 0.03 almost nothing for
        # actual sway: Dec03_21-32-33_ @ 1250 with the errors on read median
        # 0.029, passing 55% of episodes at stage 0, against 92% without them.
        # 0.05 (2.9 deg) passes 84%, and still rejects the motionless 15 deg
        # lean (0.26 chord) by 5x.
        hold_attitude_error = 0.05
        hold_fraction = 0.5
        # Seconds of UNBROKEN strict-gate hold (see strict_gate) an episode
        # must contain to count as a success, on top of surviving and holding
        # the attitude. This is the grader's own success criterion, and the
        # one the previous run never met: it survived every episode at
        # window rate 1.0, but its longest unbroken gate hold was 0.67 s
        # (median, 0/16 reached 5 s), because slip, body rate and front-foot
        # load broke the gate every fraction of a second. Without this the
        # curriculum promotes a policy the grader scores at zero. None
        # disables it.
        #
        # Off since 2026-12-03, replaced by gate_tail_fraction below. Five
        # unbroken seconds is the grader's measure, but as a PROMOTION bar it
        # never fired: window rate 0.00 in every run, even judged without
        # exploration noise (exam_fraction), because brief body-rate and COM
        # spikes break the clock about once a second in a policy that stays
        # up for all of every episode (Dec03_21-32-33_ @ 1250: 0/32 at 5 s,
        # 91-94% of the time in the gate, holds a kick-up for 10/10 s).
        gate_hold_s = None
        # Which gate the curriculum scores: "strict" (both front feet loaded
        # at every physics step, no slip -- the grader's) or "stepping" (one
        # loaded front foot is enough and slip is not checked: balancing by
        # stepping in place on the front feet is accepted, user 2026-12-03).
        gate = "stepping"
        # Fraction of the scored tail (hold_fraction) that must be inside that
        # gate, or None. Calibrated on Dec03_21-32-33_ @ 1250, exam conditions
        # (mean action, sim-to-real errors on), 64 episodes per stage, with
        # hold_attitude_error 0.05 -- the fraction of episodes passing:
        #
        #     tail in gate >=    0.70  0.75  0.80  0.85  0.90
        #     stage 0            84%   78%   75%   66%   42%
        #     stage 3            92%   88%   84%   69%   33%
        #     stage 6            59%   58%   52%   47%   20%
        #
        # 0.75: the policy that holds a kick-up today sits just under the 80%
        # promotion rate at stage 0, so it moves on once it improves a little,
        # and stalls where it starts falling (stage 6) until it learns that.
        gate_tail_fraction = 0.75
        # Fastest any joint may move in the tail, as a fraction of its rated
        # speed, or None. A guard against holds kept by thrashing the legs.
        max_tail_joint_speed = None
        # Fraction of the envs that run the policy's mean action (no
        # exploration noise), stay out of the PPO update, and alone are scored
        # for promotion: the robot runs the mean action, so that is the policy
        # to promote. 0 scores every env, as before (and never promoted).
        exam_fraction = 0.125

        # Consecutive qualifying reviews before a promotion. Demotion still
        # acts on one, which is the asymmetry that matters: being stuck above
        # the frontier costs far more than sitting a stage behind it.
        #
        # I removed this counter once, arguing that a single population-sized
        # window is already a precise estimate (standard error 0.008 against
        # a 0.40-wide dead band) so a second buys nothing. That is true about
        # ESTIMATION and beside the point. The run that followed promoted ten
        # stages at the 250-iteration minimum, back to back, while attitude
        # fell from 0.95 to 0.65 of ceiling and foot support from 0.83 to
        # 0.62 -- a degrading policy cleared the bar every single time. What
        # this buys is consolidation TIME, roughly 500 iterations a stage
        # instead of 250, which no threshold can express.
        promote_reviews = 2
        # Radians of lean past the stage's spawn cap that the attitude
        # termination must allow. Without it the last stage spawns 0.017 rad
        # inside the threshold and dies on its first outward step.
        termination_margin = 0.25

    class reward_settings(Go2Cfg.reward_settings):
        # Read by scripts/check_stand_init.py and by the termination check; no
        # reward uses base_height_target, the height target being on the centre
        # of mass instead.
        base_height_target = HANDSTAND_HEIGHT
        target_projected_gravity = TARGET_PROJECTED_GRAVITY
        # Chord on the unit sphere per error unit of attitude: projected
        # gravity is a unit vector, so a lean of phi costs 2 sin(phi/2). This
        # is 2 sin(2.5 deg), i.e. ONE ERROR UNIT AT 5 DEGREES OF LEAN.
        #
        # Deliberately tight, and sharper than it looks: _sqrdexp is
        # exp(-4 e^2), so the term is nearly dead by one tolerance -- 2 deg
        # scores 0.46 and 5 deg is already slightly negative. That is what
        # buys a crisp handstand rather than a merely survivable one, and it
        # matches the convention elsewhere here (foot drift scores 0.46 at
        # 2 cm against a 5 cm tolerance). For a 5 deg lean to be roughly
        # neutral instead, this wants to be about 0.21.
        #
        # The tolerance governs the FINISH, not the escape from a lean: the
        # gain from 15 deg to vertical is 1.28 per unit weight here and 1.13
        # at 0.21. The weight is the knob for the escape.
        #
        # LOOSENED to 0.1743 = 2 sin(5 deg), ONE ERROR UNIT AT 10 DEGREES, from
        # 0.0872 (5 deg). The strict handstand gate the maneuver is graded on
        # allows 10 deg of orientation error; holding the trunk within a
        # degree or two of an exactly vertical target was a stricter task
        # than the one graded, and it fights the bent posture, whose
        # equilibrium is not exactly vertical. Now 2 deg scores 0.82, 5 deg
        # 0.29, 10 deg (the gate's edge) -0.12 and 15 deg -0.18 (it was -0.30):
        # the climb from a 15 deg lean to upright is still 1.18 per unit
        # weight. The term's floor rises from -0.635 to -0.505, so
        # balance_alive's budget below keeps a wider margin.
        attitude_tolerance = 0.1743
        # Radians of trunk twist about the world vertical, for
        # balance_heading: one error unit at 10 degrees, like the attitude,
        # since the strict gate spends one 10 degree budget on both.
        heading_tolerance = 0.1745
        # Chord at which the handstand counts as ACHIEVED, latching the foot
        # drift anchor. Below this the robot is still righting itself and its
        # anchor follows its feet, so stepping to get upright costs nothing;
        # at this point the anchor freezes and every centimetre after is
        # charged. 0.15 is 8.6 deg -- the same value as
        # curriculum.hold_attitude_error, because it means the same thing.
        drift_settle_attitude = 0.15

        # Load-bearing even though _reward_com_height is zero-weighted: it is
        # the pendulum length in the angular-momentum normalizer.
        com_height_target = HANDSTAND_COM_HEIGHT

        # Reduced-order pendulum constants, read by HandstandPendulum.
        # from_config. No reward uses them.
        handstand_mass = HANDSTAND_MASS
        handstand_pendulum_length = HANDSTAND_PENDULUM_LENGTH
        handstand_inertia = HANDSTAND_INERTIA
        handstand_pivot_x = HANDSTAND_PIVOT_X
        handstand_pitch = HANDSTAND_PITCH
        # Loose, because varying centre-of-mass height is the control authority
        # the reduced-order model is about. 3 cm scores 0.73, 6 cm scores 0.27,
        # folding the legs to 0.30 m bottoms the term out. Not looser than
        # this: the available height range is only ~0.28 m.
        com_height_tolerance = 0.12
        # Metres of horizontal centre-of-mass offset per error unit, per axis
        # of the support frame: [perpendicular to the contact line, along it].
        #
        # Anisotropic because the support is a 0.284 m segment, not a disc.
        # Offset along x crosses the contact line, where there is no support
        # polygon at all; along y it stays inside the 0.142 m half-width.
        # Charging them equally would price a harmless 3 cm roll offset the
        # same as a 3 cm lean onto the knife edge.
        #
        # x is commensurate with angular_momentum_tolerance rather than chosen
        # independently -- see _reward_balance_offset for the capture-point
        # arithmetic that lands on 0.094 m, of which 0.06 is two-thirds. y puts
        # the polygon edge at e = 0.95.
        support_offset_tolerance = [0.06, 0.15]
        # Metres a support foot may slide from where it was planted, per error
        # unit. Against the logarithmic tail (_shaped_log_tail, the task's one
        # shaping function): 2 cm scores 0.46, 10 cm scores -0.22, and 50 cm
        # scores -0.48 while
        # still pushing back at -0.36 per metre.
        foot_drift_tolerance = 0.05
        # Metres per second of HORIZONTAL centre-of-mass speed per error unit.
        # Vertical speed is uncosted -- raising and lowering the centre of mass
        # is the control authority, and at reset the vertical component
        # (0.066 m/s) is already larger than the horizontal one.
        #
        # Measured over 256 envs: horizontal speed is 0.037 m/s at reset
        # (p95 0.060), 0.088 while the pose settles under zero actions, and
        # 0.66-0.89 at the termination boundary. At 0.25 the reset draw -- an
        # initial condition the policy does not control -- scores 0.885, the
        # settling transient 0.54, a 0.3 m/s translation -0.24, and a fall
        # bottoms out. Resolution is concentrated at the low end, since that is
        # where this term says something balance_momentum does not; in a real
        # fall the two saturate together.
        # TIGHTENED from 0.25 because this is the only RECOVERABLE term that
        # prices translation, and it turned out to be the one that matters.
        #
        # front_feet_drift measures accumulated displacement from a latched
        # anchor, so once the robot has walked 17 cm that reward is gone and
        # stopping cannot win it back -- and out in the log tail, walking a
        # further 2.5 cm costs 0.04. A policy measured at iteration 1000 had
        # learned exactly what that implies: a perfectly directed walk at
        # 0.116 m/s (|mean displacement| / mean |displacement| = 1.00), dying
        # on the 30 cm drift termination in 100% of its episodes while never
        # once falling over. Speed is different -- the moment it stops moving
        # it stops paying, at any displacement.
        #
        # 0.10 separates the two measured behaviours: a good policy runs at
        # 0.011 m/s and scores 0.93, the walker at 0.116 scores -0.15.
        #
        # The cost, and it is real: the curriculum spawn carries a CoM speed
        # the policy does not choose -- r * theta_dot, so 0.11 m/s at stage 0
        # rising to 1.9 at stage 18 -- and this charges that harder than 0.25
        # did. It is a transient of well under a second in a ten second
        # episode, and the curriculum's own hold criterion already scores only
        # the episode tail, but if the far stages stall this is the first
        # thing to re-examine.
        com_vel_tolerance = 0.10
        # In units of m*h*sqrt(g*h) = 22.6 kg m^2/s, the momentum of the whole
        # robot tipping at the pendulum's natural rate. Per axis of the support
        # frame, and note this is the OPPOSITE assignment to
        # support_offset_tolerance: [about x, about y]. Momentum about y is
        # pitch about the contact line, the underactuated mode, hence tight;
        # about x is roll, which the foot separation arrests, hence loose. A
        # displacement along x is dangerous; a rotation about x is not.
        #
        # Anchored on measurements: whole-body inertia about the contact line
        # is 6.48 kg m^2 (not m*h^2 -- the rear legs are 4.7 kg out at 0.93 m
        # and dominate the second moment), the reset distribution sits at
        # 0.0165 +/- 0.009, and a free fall at the 0.6 rad termination boundary
        # reaches 2.26 rad/s = 0.649 normalized. At 0.15 the reset state scores
        # 0.93, so an untrained policy starts near the ceiling with something
        # to protect; 0.3 rad/s of tipping scores 0.15; the boundary clamps at
        # -0.6. It is also about 1.3x the rear-leg flywheel's authority
        # (swinging the pair at 10 rad/s is dL ~ 2.6, i.e. 0.115 normalized),
        # so one tolerance is roughly one swing's worth of cancellable
        # momentum -- the right scale for a reward meant to let the policy find
        # the flywheel.
        #
        # All of these are against _sqrdexp = exp(-4 e^2): tracking_sigma is
        # 0.25, so the reward reaches 0.37 at e = 0.5, not e = 1. Halving a
        # tolerance here is a much bigger change than it looks.
        angular_momentum_tolerance = [0.25, 0.15]
        # Yaw has its own tolerance and its own reward term -- see
        # Go2Stand._reward_balance_yaw for why it must not join the norm above.
        #
        # Size this against the rate the policy actually turns at, NOT against
        # exploration noise. An earlier 0.0075 was chosen to stay off the clamp
        # under untrained random actions, which put its knee at a yaw rate of
        # 1.24 rad/s while a trained policy wobbles at about 0.15 -- eight
        # times too loose to charge for the behaviour it exists to stop.
        #
        # The drift lesson does not transfer. Drift accumulates monotonically,
        # so a clamp there is permanent and the term dies. Yaw momentum is a
        # rate and recovers, so saturating early in training is transient and
        # survivable.
        #
        # At 0.002, against the measured |L_z|/N of a trained policy: median
        # 0.00026 scores 0.93, p90 0.00082 scores 0.51, p99 0.00153 scores
        # 0.09. That charges the tail without flattening the middle. For
        # reference, rate-matching the pitch tolerance would give 0.0031.
        yaw_momentum_tolerance = 0.002

    class scaling(Go2Cfg.scaling):
        # The actor's measured joint angles, scaled like the true ones.
        dof_pos_meas = Go2Cfg.scaling.dof_pos
        # Normalize the observed height by the goal, so the critic sees ~1.0
        # when the pose is held.
        base_height = HANDSTAND_HEIGHT
        com_height = HANDSTAND_COM_HEIGHT
        com_offset = 0.1
        com_vel = 0.5
        # Metres per second per observation unit. Load-gated slip over a
        # trained rollout: median 0.008, mean 0.038, p90 0.085, p99 0.647.
        # Mostly near zero with a heavy tail, which is what a "something is
        # wrong" detector should look like. At 0.1 a planted foot reads 0.08,
        # a real slip event clears 1.0, and FOOT_SLIP_MAX bounds it at 10 --
        # the same order as dof_vel's worst case.
        foot_slip = 0.1
        # Scaled by the termination limit, so the critic reads this directly
        # as "fraction of the way to a drift death" -- 0 at the anchor, 1.0 at
        # the cliff. drift_settled_obs is deliberately absent: it is already
        # a 0/1 flag and get_state only divides when the key exists.
        foot_drift_obs = 0.30
        # Radians; 1.0 at the strict gate's 10 degree orientation edge.
        heading_error = 0.1745
        # support_momentum is deliberately absent: it is already dimensionless
        # and O(0.5) at the edge of recoverability. get_state only divides when
        # the key exists.

        # Residual radians per policy unit. Go2's default is
        # [0.5 * x for x in dof_pos] = 4 * [0.524, 1.265, 0.471], so one unit
        # of output swings a thigh over a radian -- with init_noise_std = 1.0
        # the untrained policy's exploration noise alone destroys the pose on
        # the first step. Balance needs finer authority than locomotion.
        #
        # DOUBLED from 4 * [0.1, 0.2, 0.2] for the course actuator. Those
        # values were tuned at kp 60, where one unit of thigh output is 12 Nm;
        # at the course deploy's kp 30 it was 6 Nm, and the deploy's 95 ms
        # moving average filters the per-step exploration noise further. The
        # first 100 Hz / kp 30 run learned to hold at a fraction of the 40 Hz
        # runs' pace (3 s episodes at iteration 1600 vs 10 s by 500). Doubled,
        # a unit of output is the same torque it was at kp 60.
        dof_pos_target = 4 * [0.2, 0.4, 0.4]


class Go2StandRunnerCfg(Go2RunnerCfg):
    # gym/envs/go2/go2stand_runner.py: OnPolicyRunner plus exam envs, the
    # curriculum stage in checkpoints, and the kick-up in the actor.
    runner_class_name = "Go2StandRunner"

    class actor(Go2RunnerCfg.actor):
        hidden_dims = [256, 256, 128]
        activation = "elu"
        # Ceiling on each action's exploration std, at its starting value.
        # The entropy bonus grows the std of any action the reward barely
        # depends on: the airborne rear calves reached 5-6 in Dec03_21-32-33_
        # (about 2 in earlier runs), slamming between their clip limits every
        # step and disturbing every training episode. The joints balance runs
        # on sit far below it (front thighs 0.2), so they are untouched, and
        # it never goes below init -- not the collapse that a lower
        # entropy_coef caused (see algorithm.entropy_coef).
        max_noise_std = 1.0
        # Proprioception only, deliberately: the reduced-order state is
        # critic-side. With a planted front foot the robot is kinematically a
        # fixed-base arm, so trunk attitude, trunk rate and the joint state
        # already determine the centre-of-mass state up to foot slip -- the
        # actor is not missing information in principle, it has to learn the
        # forward kinematics implicitly.
        #
        # No velocity command in this task, so "commands" is dropped.
        # projected_gravity_meas and dof_pos_meas are the true quantities
        # with the episode's IMU bias and encoder offsets applied (see
        # Go2StandCfg.sim2real) -- what the robot's sensors would report.
        # Same sizes and positions as projected_gravity and dof_pos_obs, so a
        # checkpoint trained on those loads unchanged.
        obs = [
            "base_ang_vel",
            "projected_gravity_meas",
            "dof_pos_meas",
            "dof_vel",
            "dof_pos_target",
            # foot_slip was here and is now critic-only. It is the contact
            # point's ground speed, and nothing on the real Go2 measures it:
            # the foot sensors read force, and estimating slip would need the
            # trunk's linear velocity, which is not measured either. The
            # deploy could only feed it zero, and the Dec03_04-11-27_/1000
            # checkpoint with it zeroed drops from 11/16 to 9/16 five-second
            # strict-gate holds (orientation failures 0.4% -> 3.7%). Every
            # actor input must be something the robot's own sensors report.
            #
            # LAST, and not seen by the network: the deploy's (seconds since
            # A, B pressed), zero in training. Only the kick-up in the
            # exported policy reads it (go2stand_runner.Go2StandActor).
            "kick_command",
        ]
        normalize_obs = False
        actions = ["dof_pos_target"]
        add_noise = False
        disable_actions = False

        class noise(Go2RunnerCfg.actor.noise):
            # Per-step white noise on the actor's observations, physical
            # units, applied by the runner in training only (keys are obs
            # names; the inherited gravity_vec never matched one, so gravity
            # was noise-free). Bias is per episode, in Go2StandCfg.sim2real.
            projected_gravity_meas = 0.01
            dof_pos_meas = 0.005
            base_ang_vel = 0.03
            dof_vel = 0.05

    class critic(Go2RunnerCfg.critic):
        hidden_dims = [128, 64]
        activation = "elu"
        obs = [
            "base_height",
            "base_lin_vel",
            "base_ang_vel",
            "projected_gravity",
            "dof_pos_obs",
            "dof_vel",
            "dof_pos_target",
            # The reduced-order state the rewards are built from.
            "com_offset",
            "com_height",
            "com_vel",
            "support_momentum",
            "heading_error",
            "foot_slip",
            # How close this episode is to the drift termination, and whether
            # the anchor it is measured from has latched yet. Without these
            # the critic cannot see the state that ENDS the episode, so it
            # cannot fit the return at all -- see Go2Stand._init_buffers.
            "foot_drift_obs",
            "drift_settled_obs",
        ]
        normalize_obs = False

        class reward:
            class weights:
                # Every term is a bare scalar with ceiling 1.0, so the logged
                # per-second average of each approaches its own weight at the
                # goal and a glance says how close the policy is. Goal total
                # 28.1 (17.5 shaped + 10.6 alive).
                #
                # The first three are pure functions of the reduced-order
                # state and name no joint, foot or posture, so the policy
                # chooses how it balances.
                balance_momentum = 3.0
                balance_offset = 2.0
                # Raised 1.0 -> 4.0. The task's only recoverable brake on
                # translation: drift is a sunk cost once the anchor latches,
                # speed is not. At the measured walking speed this costs the
                # policy 0.6 against the 4.0 it would collect by stopping, so
                # there is a live 4.6-point gradient toward standing still at
                # every displacement -- which the drift term stopped
                # providing past about 10 cm.
                com_vel_xy = 4.0
                # Re-enabled at 1.0 after measuring the crouch. Its docstring
                # argued the physics already discourages folding up, because a
                # shorter pendulum diverges faster. The physics does exactly
                # that -- and it is not a reward, so the policy crouched
                # anyway and ate the cost. Replaying six checkpoints of
                # Dec01_20-57-20_ at a fixed stage 3: com height fell 0.566 ->
                # 0.324 m, the divergence rate rose 4.16 -> 5.50 rad/s, mean
                # tail attitude went 0.33 -> 0.80 degrees, and the curriculum
                # window rate collapsed 95.8% -> 6.2% while survival stayed at
                # 1.00. Correlation of com height against window rate is
                # +0.95, against attitude -0.91. The gate was right; nothing
                # priced the thing it was detecting.
                #
                # 1.0 is sized on the swing, not picked round: across that
                # same 0.566 -> 0.324 range this term moves 1.346, against the
                # 0.29 of attitude reward the crouch was giving up. A 4.6x
                # counter-pressure on the only dimension that was free.
                #
                # If the policy stops MODULATING height -- the authority the
                # paper is about -- loosen com_height_tolerance rather than
                # cutting this weight. The tolerance is what sets how much
                # excursion is free; the weight only sets what drift costs.
                com_height = 1.0
                # NOT a reduced-order term despite the prefix -- it names the
                # trunk. It exists because the reduced-order state cannot see
                # a lean: the rear legs are exactly the redundancy that puts
                # the centre of mass over the contact line at ANY trunk angle,
                # so a motionless 15 degree lean scored the full goal total
                # and a policy trained for 5000 iterations learned precisely
                # that. Weighted level with balance_momentum because being
                # upright is what makes the pose a handstand rather than
                # merely a balance.
                balance_attitude = 3.0
                # The pivot tracks the live feet, so the balance terms do not
                # notice a foot sliding; these charge for foot motion directly
                # instead of corrupting the balance signal with it. Support
                # also keeps the model's precondition true -- in free flight
                # the reduced-order model does not apply at all.
                front_feet_drift = 2.0
                front_feet_support = 1.5
                # Separate from balance_momentum so it cannot swamp the pitch
                # gradient -- see Go2Stand._reward_balance_yaw.
                balance_yaw = 1.0
                # The heading balance_yaw's rate penalty never sees: a slow
                # twist about the vertical, which projected_gravity is blind
                # to and the strict gate is not. Dec03_19-57-10_/1800 drifted
                # to a median 15 degrees and failed the gate's orientation
                # check on 50-74% of samples while scoring 0.84 attitude.
                balance_heading = 2.0

                # Actuation regularisation, the three weights go2trot uses --
                # the only task here that produces physically plausible motion
                # -- at exactly its values. go2stand previously weighted NONE
                # of them, and the result was a policy running bang-bang:
                # torque at the clip 89.5% of the time, the PD target slewing
                # 1.7 rad per 10 ms control step, and joints reaching 173
                # rad/s against a URDF rating of 15.7 for the calf, 11x over.
                #
                # These are penalties: each returns a negative mean square, so
                # at the goal they contribute 0 and the goal total is
                # unchanged. They are also the only terms here NOT bounded by
                # their own shape -- control.max_dof_pos_target is what bounds
                # them, see below.
                #
                # RAISED 0.1 -> 15 and 0.05 -> 5. At go2trot's values they did
                # nothing here: over the whole Dec02_20-58-06_ run action_rate
                # cost 0.004 per second against a 25 total, while the policy
                # reversed its targets on 46% of steps (33 Hz chatter, mean
                # jump 0.053 rad, p99 0.47). That chatter is what shook the
                # front feet loose and broke the strict gate. At these weights
                # the same rollout behaviour costs about 0.6 + 0.5 per second.
                #
                # They charge chatter, not motion. A per-step difference
                # squared is frequency-dependent: a smooth 1 rad/s target
                # sweep at 40 Hz is 0.025 rad per step and costs 0.02 per
                # second here, while alternating +/-0.05 rad costs 0.15 + 0.2
                # whatever the rate. Exploration noise at init_noise_std 1.0
                # costs about 1.1 + 0.9 per second, against a ~22 total.
                #
                # The slew limit now bounds these, not the clip -- see
                # test_the_slew_limit_bounds_the_actuation_penalties.
                action_rate = 15.0
                action_rate2 = 5.0
                torques = 5.0e-6
                # Hinges on the strict gate's fast conditions, measured on
                # every physics step (Go2Stand._track_strict_gate_substep):
                # zero inside the gate, -log1p(excess) past it, so the pull is
                # strongest right at the edge the grader checks. The three
                # failures that broke the previous policy's holds were slip
                # (14.7% of steps), body rate (13.9%) and front support
                # (12.1%); nothing priced the first two at the threshold, and
                # front_feet_support is a smoothstep that is FLAT near zero
                # load, exactly where a foot is about to unload.
                #
                # Unlike the actuation penalties these are NOT voluntary -- a
                # falling robot cannot stop its body rate -- so balance_alive
                # covers their floors (-1.386, -1.386, -1.0).
                gate_body_rate = 1.0
                gate_foot_slip = 1.0
                gate_front_load = 1.0
                # A joint near its stop: the grader's range check latches, so
                # one touch fails the run. 2.0 so that resting a calf on the
                # stop (the Dec03_04 exploit) costs more than the whole
                # attitude term can pay back. Covered by balance_alive: legs
                # can be thrown into their stops in a fall.
                gate_joint_range = 2.0
                # Joint speed past the motor's rating, overridden in
                # Go2Stand._reward_dof_vel_limits because the inherited
                # version saturates 1 rad/s past the limit and would be a
                # constant across the whole range that matters.
                #
                # 3.0 from the measured separation between the two policies:
                # the good one (Nov25 iteration 1450) reads -0.010 on average
                # and is charged at all on only 2.9% of steps, the blown-up
                # one reads -0.347 and is charged on 68.6%. So this costs a
                # working policy about 0.03 of a 22.5 total and a thrashing
                # one about 1.04 -- real without being punitive.
                #
                # It is the cheap stand-in for a torque-speed curve. The
                # motor model here delivers full torque at any speed, which
                # the real one cannot, and at 3820 rad/s^2 the calf covers
                # its entire 15.7 rad/s rating in 4.1 ms -- under half a
                # control step. So nothing in the torque path bounds joint
                # speed and this is a preference competing with survival
                # rather than a limit. If joints still run past rating, the
                # fix is the torque-speed curve in _compute_torques.
                dof_vel_limits = 3.0
                # Not a shaping term -- a constant that keeps the per-step
                # total strictly positive. Without it, riding a fall down
                # costs more per step than terminating does (-1e-4), so the
                # only gradient available to an untrained policy points at
                # falling faster.
                #
                # Every term uses the LINEAR tail and floors at -0.6, except
                # front_feet_drift, which accumulates past the clamp and so
                # keeps the logarithmic tail at -0.743. The constraint:
                #
                #     balance_alive >= 0.6   * (balance_momentum
                #                                + balance_offset
                #                                + com_height
                #                                + com_vel_xy + balance_yaw)
                #                      + 0.743 * front_feet_drift
                #                      + 0.635 * balance_attitude
                #
                # Here 0.6 * 11 + 0.743 * 2 + 0.635 * 3 = 9.99, against 10.6
                # -> worst case +0.61. Three floors because there are two
                # tails and one special case: balance_attitude takes the
                # reaching tail (its termination is at 0.60 chord while the
                # linear clamp goes flat at 0.26 -- a twenty-degree dead band,
                # and the leaning policy parked at 15.1 degrees, exactly
                # there) but cannot reach the guard, its argument being a
                # chord bounded by 2.0.
                # (front_feet_support is a smoothstep in [0, 1] and cannot
                # go negative, so it never enters.)
                #
                # Lower than the 11.5 the all-logarithmic version needed,
                # because a clamped tail bottoms out shallower. Note the sign
                # of this knob was misread earlier: the measured failure is a
                # policy that walks or drifts into a termination and never
                # falls, so a LARGER alive bonus makes dying cost more
                # forgone return rather than encouraging survival at any
                # cost.
                #
                # Raised from 7.0 with balance_attitude. Note the ratio to the
                # shaped sum is preserved -- 7.0/17.5 and 9.0/22.5 are both
                # 40% -- so the relative value of surviving versus balancing
                # well has not moved.
                #
                # Raised 10.0 -> 10.6 with com_height, on the same principle
                # and for the same reason: com_height takes the linear tail,
                # so re-enabling it at 1.0 adds 0.6 to the floor sum and 10.0
                # would have left a margin of +0.009 instead of +0.609. 10.6
                # holds BOTH invariants at their previous values -- the worst
                # case stays +0.61 and the alive share stays 37.7% of the
                # 28.1 goal total (it was 37.7% of 26.5) -- so this is pure
                # bookkeeping and moves no trade-off.
                #
                # The three actuation penalties are deliberately NOT in that
                # inequality, and this is the one place the invariant is
                # knowingly relaxed. They are bounded -- the action clip caps
                # them at roughly -2.9 combined -- but covering that worst
                # case would mean an alive bonus near 12.0, pushing the
                # survive-at-all-costs pressure up by a further seven points
                # of share, which is the pressure that produced a walking
                # handstand in the first place.
                #
                # The distinction that makes this safe: the invariant exists
                # because a FALLING robot cannot stop its momentum and offset
                # terms blowing up, so without a floor it would learn that
                # dying fast is cheaper than living. Actuation cost is not
                # like that -- it is entirely the policy's own choice, zero at
                # the start of training when actions are near zero, and
                # reachable only by actively chattering at full amplitude,
                # which these very terms punish. The corner exists but nothing
                # pushes the policy into it.
                #
                # RAISE THIS IF YOU RAISE ANY OF THE SHAPED WEIGHTS. A test
                # asserts the inequality; a GPU run would not.
                #
                # Raised 10.6 -> 14.0 for the three gate_* hinges, whose
                # floors sum to 1.386 + 1.386 + 1.0 = 3.77. With the attitude
                # floor now -0.505 (10 degree tolerance) the shaped floors sum
                # to 9.60, so the worst case is 14.0 - 13.37 = +0.63, the same
                # margin as before.
                #
                # Raised 14.0 -> 16.0 for gate_joint_range, floor -1 at
                # weight 2: same +0.63 margin.
                #
                # Raised 16.0 -> 17.2 for balance_heading: reaching tail,
                # bounded by pi, floor -0.2 * log1p(pi / 0.1745) = -0.589 at
                # weight 2 -> -1.18. Same margin.
                balance_alive = 17.2

            class termination_weight:
                # The terminal reward is -weight * dt, so this is tiny by
                # construction, and deliberately so: the real disincentive to
                # falling is the forgone future return. Normal weights are
                # masked off on a terminating step, so dying gives up the full
                # per-step total over the discount horizon.
                termination = 0.01

    class algorithm(Go2RunnerCfg.algorithm):
        # 20 control steps per env per iteration (0.2 s at 100 Hz) with the
        # default 4096 envs, in ONE optimizer batch per epoch: each iteration
        # then covers the same simulated time and makes the same number of
        # gradient steps as the 40 Hz runs did with 8 steps. The curriculum
        # costs time, not steps, so this keeps it on the 40 Hz run's
        # iteration count (stage 8 at 2359, stage 10 at 2758). Each iteration
        # simulates as many physics steps as before (20 x 5 vs 8 x 12).
        rollout_size = 20 * 2**12
        batch_size = 20 * 2**12
        # Derive gamma from a time horizon rather than inheriting 0.99, which
        # at 100 Hz gives the critic only 1.0 s of lookahead (2.5 s at 40 Hz)
        # -- shorter than
        # the episode, so the policy could not value a longer hold however
        # high the cap was set. set_discount_rates() converts this using
        # ctrl_dt (task_registry.set_discount_rates).
        discount_horizon = 3.0
        # Likewise GAE's lambda: the inherited 0.95 is per step, a 0.5 s
        # advantage horizon at 40 Hz but only 0.2 s at 100 Hz. Stated in
        # seconds it stays 0.5 s (lambda 0.98 at 100 Hz).
        GAE_bootstrap_horizon = 0.5
        # Locomotion's value, and not to be lowered: at 0.001 exploration
        # collapses (action_std 1.00 -> 0.11) and the policy locks into a rigid
        # sub-second hold before it can discover active balance. A rising
        # action_std is exploration staying healthy here, not a fault.
        entropy_coef = 0.01

    class runner(Go2RunnerCfg.runner):
        experiment_name = "go2stand"
        # The course staff train 3000 iterations. An honest curriculum review
        # costs TWO episode horizons -- see curriculum.min_review_steps --
        # 2000 control steps, 100 iterations of 20 steps (algorithm above).
        # The 40 Hz run, at the same simulated time per iteration, reached
        # stage 8 at iteration 2359 and stage 10 at 2758; the kick-up needs
        # stage 8 or more.
        #
        # This is the dominant cost of the curriculum and it is set by
        # episode_length_s, not by the gate: halving the episode to 5 s would
        # halve it. Cut this budget only with that in mind.
        max_iterations = 3000
