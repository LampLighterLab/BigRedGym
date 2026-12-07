"""Reduced-order state and rewards for the handstand, without a simulator.

Built with ``Go2Stand.__new__`` and hand-assigned tensors, following
test_go2trot.py: only the attributes each method actually touches are set, so
a test failure points at the maths rather than at the physics backend.
"""

import math

from types import SimpleNamespace

import pytest
import torch

from gym.envs.go2.go2stand import Go2Stand
from gym.envs.go2.go2stand_config import (
    HANDSTAND_PITCH,
    Go2StandCfg,
    Go2StandRunnerCfg,
)

# Handstand-ish geometry, rounded: the measured pose has the centre of mass
# 0.5806 m above the support anchor and the front feet 0.284 m apart.
HEIGHT = Go2StandCfg.reward_settings.com_height_target
HALF_SPAN = 0.142


def _task(num_envs=1, masses=(1.0,), positions=None, velocities=None):
    """A Go2Stand carrying just enough state to compute the reduced order."""
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task.num_envs = num_envs
    task.device = "cpu"
    task._backend = SimpleNamespace(
        link_mass=torch.tensor([list(masses)] * num_envs, dtype=torch.float)
    )
    bodies = len(masses)
    task._rigid_body_pos = (
        torch.zeros(num_envs, bodies, 3) if positions is None else positions.clone()
    )
    task._rigid_body_lin_vel = (
        torch.zeros(num_envs, bodies, 3) if velocities is None else velocities.clone()
    )
    task._support_anchor = torch.zeros(num_envs, 3)
    # Identity frame unless a test captures a real one.
    task._support_rot = torch.eye(2).expand(num_envs, 2, 2).clone()
    return task


def _lumped(offset, velocity, mass=16.2764, height=HEIGHT):
    """One point mass at (offset, 0, height) moving at ``velocity``."""
    positions = torch.tensor([[[offset, 0.0, height]]])
    velocities = torch.tensor([[list(velocity)]])
    return _task(masses=(mass,), positions=positions, velocities=velocities)


def _tolerances(task):
    """The per-axis tolerance tensors _init_buffers would have built."""
    task._offset_tolerance = torch.tensor(
        Go2StandCfg.reward_settings.support_offset_tolerance
    )
    task._momentum_tolerance = torch.tensor(
        Go2StandCfg.reward_settings.angular_momentum_tolerance
    )
    return task


def test_static_robot_over_the_anchor_has_no_offset_and_no_momentum():
    task = _lumped(0.0, (0.0, 0.0, 0.0))
    offset, height, velocity, momentum = task._compute_reduced_order_state()

    torch.testing.assert_close(offset, torch.zeros(1, 2))
    torch.testing.assert_close(height, torch.tensor([[HEIGHT]]))
    torch.testing.assert_close(velocity, torch.zeros(1, 3))
    # The whole design rests on this: at rest the proxy is exactly zero, so
    # the reward's optimum sits where the true optimum does even though the
    # per-link positions are body origins rather than link centres of mass.
    torch.testing.assert_close(momentum, torch.zeros(1, 3))


def test_angular_momentum_matches_the_analytic_cross_product():
    mass, speed = 16.2764, 0.25
    task = _lumped(0.0, (speed, 0.0, 0.0), mass=mass)
    _, _, _, momentum = task._compute_reduced_order_state()

    # L = m * r x v with r = (0, 0, h) and v = (speed, 0, 0) gives +m*h*speed
    # about y, then normalized by m * h * sqrt(g * h) -- so the mass and the
    # height both cancel and only speed / sqrt(g * h) survives.
    expected = speed / math.sqrt(9.81 * HEIGHT)
    assert momentum[0, 1].item() == pytest.approx(expected, rel=1e-5)
    assert momentum[0, 0].item() == pytest.approx(0.0, abs=1e-7)
    assert momentum[0, 2].item() == pytest.approx(0.0, abs=1e-7)


def test_tipping_forward_raises_momentum_about_the_contact_line():
    """Sign check against d/dt L_p = (c - p) x m g.

    Gravity on a centre of mass at +x produces +y angular momentum about the
    contact line, so a robot that has started to tip forward must read a
    positive y component. Getting this backwards would invert the entire
    reward while leaving every magnitude test passing.
    """
    forward = _lumped(0.05, (0.1, 0.0, 0.0))
    backward = _lumped(-0.05, (-0.1, 0.0, 0.0))

    assert forward._compute_reduced_order_state()[3][0, 1].item() > 0.0
    assert backward._compute_reduced_order_state()[3][0, 1].item() < 0.0


def test_reduced_order_state_is_invariant_to_yaw():
    """Rotating the whole scene about z must not change what the critic sees.

    The rewards are rotation-invariant norms and would pass this trivially;
    the observations are vectors and would not, which is the only reason the
    support frame exists.
    """
    feet = torch.tensor([[[0.0, HALF_SPAN, 0.0], [0.0, -HALF_SPAN, 0.0]]])
    body = torch.tensor([[[0.03, 0.0, HEIGHT]]])
    body_vel = torch.tensor([[[0.12, -0.04, 0.0]]])
    foot_vel = torch.zeros(1, 2, 3)

    def state_at(yaw):
        cos, sin = math.cos(yaw), math.sin(yaw)
        rot = torch.tensor([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
        positions = torch.cat((body, feet), dim=1) @ rot.T
        velocities = torch.cat((body_vel, foot_vel), dim=1) @ rot.T
        task = _task(
            masses=(16.0, 0.04, 0.04), positions=positions, velocities=velocities
        )
        task.front_feet_indices = torch.tensor([1, 2])
        task._update_support_frame()
        return task._compute_reduced_order_state()

    for name, upright, turned in zip(
        ("offset", "height", "velocity", "momentum"),
        state_at(0.0),
        state_at(1.0),
    ):
        torch.testing.assert_close(upright, turned, rtol=1e-5, atol=1e-6, msg=name)


def test_support_frame_is_right_handed_with_x_along_the_nose():
    """FL is index 0 of the canonical foot order, so FL - FR points at +y."""
    feet = torch.tensor([[[0.0, HALF_SPAN, 0.022], [0.0, -HALF_SPAN, 0.022]]])
    task = _task(masses=(0.04, 0.04), positions=feet)
    task.front_feet_indices = torch.tensor([0, 1])
    task._update_support_frame()

    torch.testing.assert_close(task._support_anchor, torch.tensor([[0.0, 0.0, 0.022]]))
    # Rows are x then y: x along the nose, y along the contact line.
    torch.testing.assert_close(
        task._support_rot, torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    )


def test_support_anchor_tracks_the_feet_rather_than_staying_where_they_started():
    """The pivot is live. A pinned pivot would report an offset for a robot
    that is balanced over its real support, and the only way to null that
    offset is to lean off the feet."""
    task = _task(masses=(0.04, 0.04), positions=torch.zeros(1, 2, 3))
    task.front_feet_indices = torch.tensor([0, 1])
    task._rigid_body_pos[:] = torch.tensor(
        [[[0.0, HALF_SPAN, 0.022], [0.0, -HALF_SPAN, 0.022]]]
    )
    task._update_support_frame()
    torch.testing.assert_close(task._support_anchor[0, :2], torch.zeros(2))

    # Both feet slide 7 cm forward; the pivot must follow them.
    task._rigid_body_pos[:, :, 0] += 0.07
    task._update_support_frame()
    assert task._support_anchor[0, 0].item() == pytest.approx(0.07)


def test_degenerate_foot_separation_does_not_produce_nan():
    """Crossed or coincident feet must not poison the observation vector.

    The hip range is +/-1.047 rad, which is enough abduction to bring the feet
    together; a nan here would reach actor.obs and trip the finite-observation
    assertion in the task-registry smoke test non-deterministically.
    """
    feet = torch.zeros(1, 2, 3)
    task = _task(masses=(0.04, 0.04), positions=feet)
    task.front_feet_indices = torch.tensor([0, 1])
    task._update_support_frame()

    assert torch.isfinite(task._support_rot).all()


def _gravity_at_lean(radians, axis=2):
    """projected_gravity for a trunk leaned ``radians`` from the handstand.

    axis 2 is a pitch about the contact line (over the toes), axis 1 a roll
    along it. At zero this is the configured target -- (1, 0, 0) only for an
    exactly vertical trunk -- and the chord from the target is
    2 sin(radians / 2) either way.
    """
    target = torch.tensor(
        Go2StandCfg.reward_settings.target_projected_gravity, dtype=torch.float64
    )
    target = target / target.norm()
    if axis == 2:  # pitch: rotate about body y, which is normal to the target
        normal = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    else:  # roll: the direction normal to both the target and body y
        normal = torch.linalg.cross(
            target, torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
        )
    perpendicular = torch.linalg.cross(normal, target)
    vector = math.cos(radians) * target + math.sin(radians) * perpendicular
    return tuple(vector.tolist())


def _reward_task(
    offset=(0.0, 0.0),
    height=HEIGHT,
    momentum=(0.0, 0.0, 0.0),
    drift=0.0,
    com_vel=(0.0, 0.0, 0.0),
    gravity=None,
    heading=0.0,
):
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task.num_envs = 1
    task.device = "cpu"
    target = Go2StandCfg.reward_settings.target_projected_gravity
    task._target_projected_gravity = torch.tensor([target])
    task.projected_gravity = torch.tensor([list(gravity if gravity else target)])
    task.com_offset = torch.tensor([list(offset)])
    task.com_height = torch.tensor([[height]])
    task.com_vel = torch.tensor([list(com_vel)])
    task.support_momentum = torch.tensor([list(momentum)])
    task.heading_error = torch.tensor([[heading]])
    # One foot sitting still, the other displaced by ``drift``.
    task.front_feet_indices = torch.tensor([0, 1])
    task._front_feet_anchor = torch.zeros(1, 2, 2)
    task._rigid_body_pos = torch.zeros(1, 2, 3)
    task._rigid_body_pos[0, 1, 0] = drift
    return _tolerances(task)


def test_every_reward_peaks_at_exactly_one_at_the_goal():
    task = _reward_task()
    for reward in (
        task._reward_balance_momentum,
        task._reward_balance_offset,
        task._reward_com_height,
        task._reward_com_vel_xy,
        task._reward_front_feet_drift,
        task._reward_balance_yaw,
        task._reward_balance_attitude,
        task._reward_balance_heading,
        task._reward_balance_alive,
    ):
        assert reward().item() == pytest.approx(1.0)
        assert reward().shape == (1,)


def test_vertical_com_velocity_is_free_but_horizontal_is_not():
    """The reduced-order model's own split. Raising and lowering the centre of
    mass is the control authority the paper studies, so it must not be priced;
    horizontal travel means the robot is relocating rather than balancing."""
    speed = Go2StandCfg.reward_settings.com_vel_tolerance

    rising = _reward_task(com_vel=(0.0, 0.0, 4.0 * speed))
    assert rising._reward_com_vel_xy().item() == pytest.approx(1.0)

    for direction in ((speed, 0.0, 0.0), (0.0, speed, 0.0)):
        moving = _reward_task(com_vel=direction)._reward_com_vel_xy()
        # Isotropic in the horizontal plane: stepping is equally wrong in any
        # direction, unlike the offset and momentum terms.
        assert moving.item() == pytest.approx(math.exp(-4.0) - 0.2, rel=1e-5)


def test_tolerances_are_anisotropic_and_not_transposed():
    """The axis roles are OPPOSITE for displacement and rotation.

    A displacement along x leaves the contact line, where there is no support
    polygon -- dangerous. A rotation about x is roll, which the 0.284 m foot
    separation arrests -- benign. Transposing the two tolerance vectors would
    invert both judgements while leaving every magnitude test passing.
    """
    magnitude = 0.05

    off_x = _reward_task(offset=(magnitude, 0.0))._reward_balance_offset()
    off_y = _reward_task(offset=(0.0, magnitude))._reward_balance_offset()
    assert off_x.item() < off_y.item(), "offset across the contact line must cost more"

    mom_x = _reward_task(momentum=(magnitude, 0.0, 0.0))._reward_balance_momentum()
    mom_y = _reward_task(momentum=(0.0, magnitude, 0.0))._reward_balance_momentum()
    assert mom_y.item() < mom_x.item(), "momentum about the contact line must cost more"


def test_foot_drift_reports_the_worst_foot_not_the_average():
    """A pivot about one planted foot sweeps the other through twice the
    distance a mean would report, halving the cost of the exact behaviour
    this term exists to stop."""
    one_foot_moved = _reward_task(drift=0.06)._reward_front_feet_drift()
    both_still = _reward_task(drift=0.0)._reward_front_feet_drift()
    assert one_foot_moved.item() < both_still.item()

    # The mean would be 0.03 and score distinctly better than the max of 0.06.
    tolerance = Go2StandCfg.reward_settings.foot_drift_tolerance
    error = 0.06 / tolerance
    expected = math.exp(-4 * error**2) - 0.2 * math.log1p(error)
    assert one_foot_moved.item() == pytest.approx(expected, rel=1e-5)


def test_front_feet_support_reaches_one_only_when_both_feet_carry_their_share():
    task = Go2Stand.__new__(Go2Stand)
    task.front_feet_indices = torch.tensor([0, 1])
    task._backend = SimpleNamespace(link_mass=torch.tensor([[8.0, 8.0]]))
    # Half the body weight on each foot is a fully loaded support pair.
    half_weight = 0.5 * 9.81 * 16.0
    task.contact_forces = torch.zeros(1, 2, 3)
    task.contact_forces[0, :, 2] = half_weight
    assert task._reward_front_feet_support().item() == pytest.approx(1.0)

    # One foot carrying everything while the other hops is a full failure,
    # not the 0.5 a mean would report.
    task.contact_forces[0, 1, 2] = 0.0
    assert task._reward_front_feet_support().item() == pytest.approx(0.0)


@pytest.mark.parametrize("magnitude", [0.02, 0.05, 0.2])
def test_offset_and_momentum_rewards_are_sign_symmetric(magnitude):
    # rel=1e-5 rather than the default: exp amplifies a float32 input
    # difference by about 6x here, which is enough to break an exact compare.
    positive = _reward_task(offset=(magnitude, 0.0))._reward_balance_offset()
    negative = _reward_task(offset=(-magnitude, 0.0))._reward_balance_offset()
    assert positive.item() == pytest.approx(negative.item(), rel=1e-5)

    up = _reward_task(momentum=(0.0, magnitude, 0.0))._reward_balance_momentum()
    down = _reward_task(momentum=(0.0, -magnitude, 0.0))._reward_balance_momentum()
    assert up.item() == pytest.approx(down.item(), rel=1e-5)


def test_height_reward_is_two_sided():
    """Overshoot is as bad as undershoot -- the pose is already 0.5 mm from
    its kinematic ceiling, so there is nothing above the target to reach for."""
    short = _reward_task(height=HEIGHT - 0.05)._reward_com_height()
    tall = _reward_task(height=HEIGHT + 0.05)._reward_com_height()
    assert short.item() == pytest.approx(tall.item(), rel=1e-5)
    assert short.item() < 1.0


def test_yaw_is_costed_by_its_own_term_and_cannot_swamp_the_balance_signal():
    """Yaw is costed, and by a separate term rather than a third component of
    balance_momentum's norm.

    The separation is the point: a norm's gradient splits as v_i/||v||, and
    yaw momentum is excited so much more easily than pitch (I_zz = 0.136 vs
    I_yy = 6.48 kg m^2) that it reaches 97% of a combined norm within 0.1 s of
    exploration, leaving the balance signal with almost none of its own.
    """
    spinning = _reward_task(momentum=(0.0, 0.0, 0.01))
    assert spinning._reward_balance_yaw().item() < 1.0, "yaw must not be free"

    # ...and it must leave balance_momentum completely alone.
    assert spinning._reward_balance_momentum().item() == pytest.approx(1.0)

    # Symmetric: spinning either way costs the same.
    widdershins = _reward_task(momentum=(0.0, 0.0, -0.01))._reward_balance_yaw()
    assert spinning._reward_balance_yaw().item() == pytest.approx(
        widdershins.item(), rel=1e-5
    )


def test_yaw_tolerance_bites_at_the_rate_the_policy_actually_turns():
    """Size the tolerance against the operating range, not against noise.

    An earlier value was chosen to stay off the clamp under untrained random
    actions. That put its knee at a yaw rate of 1.24 rad/s while a trained
    policy wobbles at roughly 0.15 -- so the term scored near its ceiling
    while the robot visibly rotated, and its weight was a dead knob.

    Measured |L_z|/N from a trained rollout, which is what these anchor to.
    """
    median, p90, p99 = 0.00026, 0.00082, 0.00153

    scores = [
        _reward_task(momentum=(0.0, 0.0, v))._reward_balance_yaw().item()
        for v in (median, p90, p99)
    ]
    assert scores[0] > 0.85, "a quiet robot must not be punished"
    assert 0.3 < scores[1] < 0.75, "the typical wobble must cost something real"
    assert scores[2] < 0.3, "the tail must be clearly bad"

    # Early training runs far out -- 0.0129 is e = 6.45 -- and on the linear
    # tail that is past the clamp, so the term is a constant there. Accepted
    # for yaw specifically: it is a RATE, and a recovering robot brings it
    # back through the clamp within a step or two. The quantities that can
    # PARK past the clamp (foot drift, trunk attitude) use the logarithmic
    # tail instead -- see Go2Stand._shaped.
    noisy = _reward_task(momentum=(0.0, 0.0, 0.0129))._reward_balance_yaw()
    assert noisy.item() == pytest.approx(math.exp(-4 * 6.45**2) - 0.6, abs=1e-6)


def test_drift_gradient_survives_many_tolerances_of_displacement():
    """Drift must never flatten into a constant.

    It accumulates monotonically against a reset-planted anchor, so it reaches
    any clamp within about half a second and stays there for the rest of the
    episode. A constant is invisible to PPO -- GAE cancels it and advantages
    are variance-normalized -- so a clamped term's weight would stop meaning
    anything. Hence the logarithmic tail; against a clamp at e = 3 every
    assertion below is an equality.
    """
    scores = [
        _reward_task(drift=d)._reward_front_feet_drift().item() for d in (0.3, 0.5, 1.0)
    ]
    assert scores[0] > scores[1] > scores[2], "gradient must survive past 3 tolerances"

    # And the push is still real, not a rounding artefact.
    assert scores[0] - scores[1] > 0.05
    assert scores[1] - scores[2] > 0.1


def test_dense_rewards_are_bounded_below_so_falling_beats_nothing():
    """Every tail is bounded, so riding a fall down is never worth less than
    terminating.

    A terminating step costs only -weight * dt = -1e-4, so an unbounded tail
    would make finishing the fall the best available action -- and the only
    gradient an untrained policy has.
    """
    far = _reward_task(
        offset=(100.0, 0.0),
        height=-100.0,
        momentum=(100.0, 0.0, 100.0),
        drift=100.0,
        com_vel=(100.0, 0.0, 0.0),
        # Fully inverted: the largest chord there is.
        gravity=tuple(-g for g in Go2StandCfg.reward_settings.target_projected_gravity),
        # Facing backwards: the largest twist there is.
        heading=math.pi,
    )
    # TWO shaping functions, so two floors. Most terms take the linear tail
    # and bottom at its e = 3 clamp; the two that can PARK past that clamp
    # keep the logarithmic one and bottom lower.
    linear_floor = math.exp(-4 * 3.0**2) - 0.6
    log_floor = math.exp(-4 * 40.0**2) - 0.2 * math.log1p(40.0)
    assert log_floor < linear_floor, "the reaching tail must bottom lower"

    unbounded = (
        "balance_momentum",
        "balance_offset",
        "com_height",
        "com_vel_xy",
        "balance_yaw",
    )
    for name in unbounded:
        assert getattr(far, f"_reward_{name}")().item() == pytest.approx(
            linear_floor, abs=1e-6
        )

    # front_feet_drift accumulates against a latched anchor, so it reaches
    # the logarithmic guard itself.
    assert far._reward_front_feet_drift().item() == pytest.approx(log_floor, abs=1e-6)

    # balance_attitude also takes the reaching tail -- its termination sits
    # well past the linear clamp -- but it can never get as far, because its
    # argument is a chord on the unit sphere and so cannot exceed 2.0.
    worst_chord = 2.0 / Go2StandCfg.reward_settings.attitude_tolerance
    attitude_floor = math.exp(-4 * worst_chord**2) - 0.2 * math.log1p(worst_chord)
    assert far._reward_balance_attitude().item() == pytest.approx(
        attitude_floor, abs=1e-6
    )
    # The chord bound stops it short of the logarithmic guard, and short of
    # the 0.635 that balance_alive is budgeted against. (At the old 5 degree
    # tolerance it also bottomed below the linear floor; at 10 degrees it
    # bottoms at -0.505, above it.)
    assert log_floor < attitude_floor, "the chord bound must stop it short of the guard"
    assert attitude_floor >= -0.635, "balance_alive is budgeted for at most -0.635"

    # balance_heading takes the reaching tail too, bounded by pi.
    worst_twist = math.pi / Go2StandCfg.reward_settings.heading_tolerance
    heading_floor = math.exp(-4 * worst_twist**2) - 0.2 * math.log1p(worst_twist)
    assert far._reward_balance_heading().item() == pytest.approx(
        heading_floor, abs=1e-6
    )
    assert log_floor < heading_floor, "pi must stop it short of the guard"

    # The alive bonus must outweigh every floor at once, or the per-step
    # total goes negative and terminating becomes the cheaper option.
    # front_feet_support is a smoothstep in [0, 1] and cannot go negative, so
    # it does not enter. Summed from the config rather than hardcoded, so
    # adding a term or retuning a weight fails here rather than in a GPU run.
    # The strict-gate hinges, driven far past every threshold: a falling
    # robot spins, slides and unloads its feet whether it wants to or not, so
    # these are NOT voluntary and the alive bonus must cover them.
    far._step_max_body_rate = torch.tensor([100.0])
    far._step_max_slip = torch.tensor([100.0])
    far._step_min_front_load = torch.tensor([0.0])
    hinge_floor = -math.log1p(Go2StandCfg.strict_gate.hinge_clamp)
    # A calf jammed past its stop.
    far.dof_pos = torch.tensor([[0.0, 0.0, -0.80]])
    far.dof_pos_limits = torch.tensor([[-1.0, 1.0], [-1.0, 3.0], [-2.7, -0.838]])
    gates = ("gate_body_rate", "gate_foot_slip", "gate_front_load", "gate_joint_range")
    gate_floors = {name: getattr(far, f"_reward_{name}")().item() for name in gates}
    assert gate_floors["gate_body_rate"] == pytest.approx(hinge_floor, abs=1e-6)
    assert gate_floors["gate_foot_slip"] == pytest.approx(hinge_floor, abs=1e-6)
    assert gate_floors["gate_front_load"] == pytest.approx(-1.0, abs=1e-6)
    assert gate_floors["gate_joint_range"] == pytest.approx(-1.0, abs=1e-6)

    weights = Go2StandRunnerCfg().critic.reward.weights
    worst = (
        linear_floor
        * sum(getattr(weights, name) for name in unbounded if hasattr(weights, name))
        + log_floor * weights.front_feet_drift
        + attitude_floor * weights.balance_attitude
        + heading_floor * weights.balance_heading
        + sum(floor * getattr(weights, name) for name, floor in gate_floors.items())
    )
    assert weights.balance_alive + worst > 0.0
    # ...and not merely by a hair. `> 0.0` is the property that matters in
    # principle, but it is a useless tripwire in practice: re-enabling
    # com_height at 1.0 while leaving balance_alive at 10.0 gives a margin of
    # +0.009, which satisfies the strict inequality and would have sailed
    # through to a GPU run. The historical margin is +0.61, so require most of
    # it and force the alive bonus to be raised alongside any shaped weight --
    # which is what the config comment tells the reader to do.
    assert weights.balance_alive + worst > 0.5, (
        f"positivity margin is only {weights.balance_alive + worst:+.3f} -- "
        "raise balance_alive to match the shaped weights"
    )
    # com_height is ON, and it takes the linear tail, so it is already inside
    # the `unbounded` sum above -- re-enabling it raised the floor by 0.6 and
    # balance_alive 10.0 -> 10.6 to keep the same margin. Asserted explicitly
    # because the sum uses hasattr, so a term silently dropped from the config
    # would shrink the requirement rather than fail.
    assert weights.com_height == 1.0
    assert "com_height" in unbounded

    # Every configured weight must be accounted for, or this test quietly
    # stops testing the thing it exists for. A new shaped term that nobody
    # adds to `unbounded` would otherwise sail through while the alive bonus
    # silently fails to cover it.
    #
    # The actuation penalties are excluded DELIBERATELY, not forgotten: they
    # are bounded by control.max_dof_pos_target rather than by the alive
    # bonus, and they are the policy's own choice rather than something a
    # falling robot is forced into. See the balance_alive comment.
    voluntary = {"action_rate", "action_rate2", "torques", "dof_vel_limits"}
    accounted = (
        set(unbounded)
        | {"front_feet_drift", "balance_attitude", "balance_heading"}
        | set(gates)
        | voluntary
        | {"balance_alive"}
        # a smoothstep in [0, 1]; cannot go negative, so it never enters
        | {"front_feet_support"}
    )
    configured = {n for n in dir(weights) if not n.startswith("_")}
    assert configured <= accounted, (
        f"unaccounted reward weights: {sorted(configured - accounted)} -- "
        "decide whether the alive bonus must cover them"
    )


def _heading_task(quaternions):
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task.base_quat = torch.tensor(quaternions, dtype=torch.float)
    task._target_quat = torch.tensor([Go2StandCfg.init_state.rot], dtype=torch.float)
    task.heading_error = torch.zeros(len(quaternions), 1)
    task._update_heading()
    return task.heading_error[:, 0]


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def test_heading_reads_a_twist_about_the_vertical_and_ignores_a_lean():
    """The quantity the strict gate sees and projected_gravity cannot: the
    handstand pose turned about the world vertical by psi reads psi; tipped
    about a horizontal axis it reads zero; q and -q agree."""
    target = tuple(Go2StandCfg.init_state.rot)
    quats, expected = [], []
    for psi in (0.0, 0.1, -0.3, 1.0, 3.0):
        yaw = (0.0, 0.0, math.sin(psi / 2), math.cos(psi / 2))
        quats.append(_quat_mul(yaw, target))
        expected.append(psi)
    lean = (math.sin(0.1), 0.0, 0.0, math.cos(0.1))  # 11.5 deg about world x
    quats.append(_quat_mul(lean, target))
    expected.append(0.0)
    quats.append(tuple(-c for c in quats[2]))  # same rotation as psi = -0.3
    expected.append(-0.3)
    torch.testing.assert_close(
        _heading_task(quats), torch.tensor(expected), rtol=0, atol=1e-5
    )


def test_heading_reward_prefers_facing_the_target():
    scores = [
        _reward_task(heading=h)._reward_balance_heading().item()
        for h in (0.0, 0.05, 0.1745, 0.35, 1.0)
    ]
    assert scores == sorted(scores, reverse=True) and scores[0] == pytest.approx(1.0)
    # 15 degrees -> upright is worth a full point per unit weight.
    assert scores[0] - _reward_task(heading=0.26)._reward_balance_heading().item() > 1.0


def _slip_task(linear, angular, quaternion=(0.0, 0.0, 0.0, 1.0), load=1.0):
    """A Go2Stand carrying just the two front feet, moving as given.

    ``load`` is each foot's share of body weight: 1.0 is a fully planted
    support pair, 0.0 is a foot in the air.
    """
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task.num_envs = 1
    task.device = "cpu"
    task.front_feet_indices = torch.tensor([0, 1])
    task.foot_slip = torch.zeros(1, 2)
    task._foot_sphere_offset = torch.tensor(Go2StandCfg.asset.foot_sphere_offset)
    task._foot_contact_drop = torch.tensor([0.0, 0.0, -Go2StandCfg.asset.foot_radius])
    task._rigid_body_quat = torch.tensor([[list(quaternion)] * 2])
    task._rigid_body_lin_vel = torch.tensor([[list(linear)] * 2])
    task._rigid_body_ang_vel = torch.tensor([[list(angular)] * 2])
    # _foot_load normalizes by share * g * total mass, so with share=0.5 a
    # foot carrying half of 16 kg reads a full 1.0.
    task._backend = SimpleNamespace(link_mass=torch.tensor([[8.0, 8.0]]))
    task.contact_forces = torch.zeros(1, 2, 3)
    task.contact_forces[0, :, 2] = load * 0.5 * 9.81 * 16.0
    return task


def test_pure_rolling_reads_as_no_slip():
    """The reason slip is measured at the contact point and not at the body
    origin. A 22 mm sphere rolling without sliding still moves its origin at
    radius x omega, which an origin-velocity measure would report as slip."""
    rate = 3.0
    radius = Go2StandCfg.asset.foot_radius
    # omega about +y with the contact below gives the contact point
    # -rate*radius in x, so an origin moving at +rate*radius rolls exactly.
    task = _slip_task(linear=(rate * radius, 0.0, 0.0), angular=(0.0, rate, 0.0))
    task._update_foot_slip()

    origin_speed = torch.linalg.norm(task._rigid_body_lin_vel[0, 0, :2]).item()
    assert origin_speed == pytest.approx(rate * radius, rel=1e-5)
    assert origin_speed > 0.06, "the test is vacuous if the origin is not moving"
    torch.testing.assert_close(task.foot_slip, torch.zeros(1, 2), atol=2e-4, rtol=0)


def test_a_sliding_foot_reports_its_own_speed():
    task = _slip_task(linear=(0.12, -0.05, 0.0), angular=(0.0, 0.0, 0.0))
    task._update_foot_slip()
    expected = math.hypot(0.12, 0.05)
    torch.testing.assert_close(
        task.foot_slip, torch.full((1, 2), expected), rtol=1e-5, atol=0
    )


def test_vertical_foot_motion_is_not_slip():
    """Lifting a foot is not sliding; only the horizontal component counts."""
    task = _slip_task(linear=(0.0, 0.0, 0.8), angular=(0.0, 0.0, 0.0))
    task._update_foot_slip()
    torch.testing.assert_close(task.foot_slip, torch.zeros(1, 2), atol=1e-6, rtol=0)


def test_slip_is_clipped_so_a_crash_cannot_spike_the_observation():
    """Observations are not normalized here, so an unbounded value reaches the
    network raw. A crashing robot hits 7.6 m/s against a 0.58 m/s p99."""
    task = _slip_task(linear=(50.0, 0.0, 0.0), angular=(0.0, 0.0, 0.0))
    task._update_foot_slip()
    cap = Go2StandCfg.asset.foot_slip_max
    torch.testing.assert_close(task.foot_slip, torch.full((1, 2), cap), rtol=0, atol=0)


def test_an_airborne_foot_reports_no_slip():
    """The gate, and the reason it exists.

    A foot in the air has no contact point, but the contact-point formula
    still evaluates one and a swinging foot produces a large value. Ungated,
    the observation saturated its clip for 1% of samples at 34x the true
    loaded mean -- telling the policy the floor was giving way every time it
    picked a foot up.
    """
    airborne = _slip_task(linear=(0.4, 0.0, 0.0), angular=(0.0, 0.0, 0.0), load=0.0)
    airborne._update_foot_slip()
    torch.testing.assert_close(airborne.foot_slip, torch.zeros(1, 2), atol=1e-7, rtol=0)

    # The same motion with the foot planted is real slip.
    planted = _slip_task(linear=(0.4, 0.0, 0.0), angular=(0.0, 0.0, 0.0), load=1.0)
    planted._update_foot_slip()
    assert planted.foot_slip[0, 0].item() == pytest.approx(0.4, rel=1e-5)


def test_slip_scales_smoothly_with_how_much_weight_the_foot_carries():
    """A smoothstep gate, so nothing jumps at lift-off -- a hard contact
    threshold would put a discontinuity in a critic observation."""
    speeds = [
        _slip_task(linear=(0.4, 0.0, 0.0), angular=(0.0, 0.0, 0.0), load=f)
        for f in (0.0, 0.25, 0.5, 0.75, 1.0)
    ]
    for task in speeds:
        task._update_foot_slip()
    values = [t.foot_slip[0, 0].item() for t in speeds]
    assert values == sorted(values), "gate must be monotone in load"
    assert values[0] == pytest.approx(0.0)
    assert values[-1] == pytest.approx(0.4, rel=1e-5)
    # Strictly between the ends, not a disguised step function.
    assert 0.0 < values[2] < 0.4


# ------------ attitude ----------------


def test_only_the_attitude_term_can_tell_a_handstand_from_a_lean():
    """The regression test for the bug this term exists to fix.

    A robot standing MOTIONLESS at 15 degrees of lean, with its mass arranged
    so the centre of mass sits over the contact line, is indistinguishable
    from a handstand to every reduced-order term: all the velocities are zero
    so the momentum vanishes, and the offset vanishes by construction. A
    policy trained 5000 iterations without an attitude term found exactly
    that pose and held it 99.2% of the time.

    (front_feet_support is not exercised here -- it needs contact forces the
    fixture does not build -- but it too is at ceiling for a planted robot.)
    """
    lean = _reward_task(gravity=_gravity_at_lean(math.radians(15.0)))

    for blind in (
        lean._reward_balance_momentum,
        lean._reward_balance_offset,
        lean._reward_com_vel_xy,
        lean._reward_balance_yaw,
        lean._reward_front_feet_drift,
    ):
        assert blind().item() == pytest.approx(1.0), (
            "a reduced-order term noticed a lean it cannot see"
        )

    assert lean._reward_balance_attitude().item() < 0.0, (
        "the attitude term must price the lean every other term misses"
    )

    # And the weighted totals must now differ, which is the whole point.
    weights = Go2StandRunnerCfg().critic.reward.weights
    upright = _reward_task()
    assert (
        weights.balance_attitude * lean._reward_balance_attitude().item()
        < weights.balance_attitude * upright._reward_balance_attitude().item()
    )


def test_attitude_is_blind_to_rotation_about_the_gravity_axis():
    """Spinning about the trunk's own long axis leaves projected gravity at
    the target, so this term must read exactly 1.0 -- yaw is balance_yaw's
    job and the two must not double-charge the same mode."""
    spun = _reward_task(gravity=_gravity_at_lean(0.0))
    assert spun._reward_balance_attitude().item() == pytest.approx(1.0)


def test_attitude_is_sign_symmetric_and_isotropic():
    """Over the toes and over the heels cost the same, and so does the same
    tilt sideways: the term is a pose measure, not a balance measure, and a
    handstand leaning left is as wrong as one leaning forward."""
    angle = math.radians(8.0)
    scores = [
        _reward_task(gravity=_gravity_at_lean(s * angle, axis=a))
        ._reward_balance_attitude()
        .item()
        for a in (1, 2)
        for s in (1.0, -1.0)
    ]
    assert max(scores) - min(scores) < 1e-6


def test_attitude_does_not_constrain_centre_of_mass_height():
    """Height is the control authority the reduced-order model is about, which
    is why com_height is unweighted. This term is a function of projected
    gravity alone, so it must be flat in height."""
    scores = {
        height: _reward_task(height=height)._reward_balance_attitude().item()
        for height in (0.30, 0.45, HEIGHT, 0.62)
    }
    assert max(scores.values()) - min(scores.values()) < 1e-9


def test_attitude_tolerance_bites_at_the_lean_the_policy_actually_held():
    """Calibration, anchored on measurement rather than taste.

    The policy trained without this term held a median 15.1 degrees of lean
    and was within 5 degrees of vertical 0.8% of the time. The tolerance is
    sized on the strict handstand gate, which allows 10 degrees: a hold within
    a couple of degrees is near ceiling, the gate's edge is negative, the
    measured lean is clearly bad, and the band between carries real gradient.
    (At the previous 5 degree tolerance 2 degrees scored only 0.46.)
    """
    score = lambda d: (  # noqa: E731
        _reward_task(gravity=_gravity_at_lean(math.radians(d)))
        ._reward_balance_attitude()
        .item()
    )

    assert score(1.0) > 0.9, "a tight handstand must sit near ceiling"
    assert 0.7 < score(2.0) < 0.9, "a 2 degree hold is good, not perfect"
    assert 0.15 < score(5.0) < 0.4, "the near field must carry the precision"
    assert score(10.0) < 0.0, "the strict gate's edge must already cost"
    assert score(15.1) < -0.15, "the measured lean must be clearly bad"
    assert score(1.0) - score(15.1) > 1.1, "upright must be worth climbing to"
    # Monotone all the way out to the attitude termination at 34.9 deg. This
    # is why attitude keeps the logarithmic tail: a clamp at e = 3 goes flat
    # at 15 deg, which is exactly where the leaning policy parked.
    assert score(5.0) > score(10.0) > score(15.1) > score(25.0) > score(34.0)
    assert score(10.0) - score(20.0) > 0.05, "the tail must still pull it in"


# ------------ the drift latch ----------------


def _drift_task(num_envs=1):
    """A Go2Stand carrying just what _settle_drift and _foot_drift touch."""
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task.num_envs = num_envs
    task.device = "cpu"
    target = Go2StandCfg.reward_settings.target_projected_gravity
    task._target_projected_gravity = torch.tensor([target])
    task.projected_gravity = torch.tensor([list(target)]).repeat(num_envs, 1)
    task.front_feet_indices = torch.tensor([0, 1])
    task._rigid_body_pos = torch.zeros(num_envs, 2, 3)
    task._front_feet_anchor = torch.zeros(num_envs, 2, 2)
    task._drift_settled = torch.zeros(num_envs, dtype=torch.bool)
    task.foot_drift_obs = torch.zeros(num_envs, 1)
    task.drift_settled_obs = torch.zeros(num_envs, 1)
    return _tolerances(task)


def _place_feet(task, x):
    task._rigid_body_pos[:, :, 0] = x


def _lean_to(task, degrees):
    task.projected_gravity[:] = torch.tensor([_gravity_at_lean(math.radians(degrees))])


def test_stepping_is_free_until_the_handstand_is_achieved():
    """The whole point of the latch: recovering from a far spawn genuinely
    requires stepping, so the anchor follows the feet until the robot is
    upright. A flat drift limit without this would kill exactly the recovery
    the curriculum exists to teach."""
    task = _drift_task()
    _lean_to(task, 25.0)  # still righting itself

    for x in (0.0, 0.1, 0.25, 0.5):
        _place_feet(task, x)
        task._settle_drift()
        assert task._foot_drift().item() == pytest.approx(0.0, abs=1e-6), (
            "a robot still getting upright was charged for stepping"
        )
    assert not task._drift_settled.any()
    assert task._reward_front_feet_drift().item() == pytest.approx(1.0)


def test_the_anchor_lands_where_the_handstand_was_achieved():
    """Not at reset, and not a step late."""
    task = _drift_task()
    _lean_to(task, 25.0)
    _place_feet(task, 0.40)
    task._settle_drift()

    _lean_to(task, 1.0)  # arrives upright, still standing at x = 0.40
    task._settle_drift()
    assert task._drift_settled.all()
    assert task._front_feet_anchor[0, 0, 0].item() == pytest.approx(0.40)
    assert task._foot_drift().item() == pytest.approx(0.0, abs=1e-6)


def test_the_latch_does_not_release_when_the_trunk_tips_again():
    """The anti-exploitation property. If tipping re-planted the anchor the
    policy could tip briefly, reset its reference and step on freely --
    exactly the kind of loophole this task's history says gets found."""
    task = _drift_task()
    _lean_to(task, 1.0)
    _place_feet(task, 0.0)
    task._settle_drift()
    assert task._drift_settled.all()

    # Tip well past the settle threshold and walk away.
    _lean_to(task, 25.0)
    _place_feet(task, 0.30)
    task._settle_drift()

    assert task._drift_settled.all(), "the latch released"
    assert task._front_feet_anchor[0, 0, 0].item() == pytest.approx(0.0), (
        "tipping re-planted the anchor"
    )
    assert task._foot_drift().item() == pytest.approx(0.30)


def test_drift_past_the_limit_is_charged_and_the_limit_separates_the_two_policies():
    """Calibration against the two measured policies, replayed over 153k
    env-steps each. Sized on the good policy's WORST case, not its median:
    iteration 1450 runs 4.7 cm median and 8.7 cm p90 but reaches 18.8 cm, so
    a 0.20 m limit would have clipped its tail for nothing. The walker runs
    57 cm median."""
    limit = Go2StandCfg.termination.max_foot_drift
    assert limit > 0.188, "would clip the good policy's worst observed step"
    assert limit < 0.57, "would not end the walker's episodes"

    task = _drift_task()
    _lean_to(task, 1.0)
    task._settle_drift()

    for good in (0.047, 0.087, 0.188):  # median, p90, worst seen
        _place_feet(task, good)
        assert task._foot_drift().item() < limit
    _place_feet(task, 0.573)  # the walker
    assert task._foot_drift().item() > limit
    # And it is priced, not merely fatal.
    assert task._reward_front_feet_drift().item() < 0.0


# ------------ the action clip ----------------


# Twelve joints rated as the Go2 is: hip, thigh, calf per leg.
GO2_RATINGS = torch.tensor(4 * [30.1, 30.1, 15.7])


def _target_task(target, previous=None, alpha=None, slew=None, margin=None):
    """A Go2Stand carrying just what _pre_decimation_step reads.

    ``previous`` is last control step's commanded target, which the filter
    and the slew limit work from; it defaults to zero, the posture a reset
    leaves. ``alpha`` is the low-pass coefficient, off by default so each
    test isolates one mechanism; pass the config's to test the filter.
    ``slew`` and ``margin`` switch on the slew limit and the joint-range
    clamp, which the course-deploy config leaves off (the deploy has
    neither) but the env still implements.
    """
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task.cfg.control.target_filter_alpha = alpha
    task.cfg.control.target_slew_fraction = slew
    task.cfg.control.target_range_margin = margin
    task.num_envs = 1
    task.device = "cpu"
    task.num_actuators = 12
    task.actuated_dof_indices = torch.arange(12)
    task.dof_vel_limits = GO2_RATINGS.clone()
    task.dt = 1.0 / Go2StandCfg.control.ctrl_frequency
    task.dof_pos_target = torch.tensor([list(target)], dtype=torch.float)
    previous = (
        torch.zeros(1, 12) if previous is None else torch.tensor([list(previous)])
    )
    task.dof_pos_history = previous.tile(1, 3)
    # Joint stops far away unless a test sets real ones, so each test
    # isolates the mechanism it is about.
    task.dof_pos_limits = torch.tensor([[-10.0, 10.0]] * 12)
    task.default_dof_pos = torch.zeros(1, 12)
    task._init_strict_gate_buffers()
    return task


SLEW = 0.7  # the fraction the 40 Hz configuration used


def _slew_step():
    """Per-joint target slew allowed in one control step at SLEW."""
    return SLEW * GO2_RATINGS / Go2StandCfg.control.ctrl_frequency


def test_the_pd_target_is_clipped_to_something_a_joint_can_reach():
    """The actor is an unsquashed Gaussian and nothing downstream bounds it.

    Without this clip a trained policy commanded 132 rad of joint target --
    twenty-one revolutions of a joint with about two of travel -- and drove
    joints to 173 rad/s against the calf's 15.7 rad/s URDF rating.
    """
    limit = Go2StandCfg.control.max_dof_pos_target
    request = [131.8, -121.3, 0.39, -0.96, 0.0, 2.0] + 6 * [0.0]
    # Start from where the clip would land, so the slew limit is idle and
    # this tests the clip alone.
    task = _target_task(
        request, previous=[limit, -limit, 0.39, -0.96, 0.0, limit] + 6 * [0.0]
    )
    task._pre_decimation_step()

    assert task.dof_pos_target.abs().max().item() <= limit
    # What a working policy asks for must pass through untouched: the good
    # checkpoint ran 0.39 rad at p99 and 0.96 at its worst.
    torch.testing.assert_close(
        task.dof_pos_target[0, 2:4], torch.tensor([0.39, -0.96]), atol=1e-6, rtol=0
    )
    assert limit > 0.96, "would constrain a policy already shown to work"
    assert limit < 10.0, "too loose to bound the actuation penalties usefully"


def test_the_target_cannot_outrun_the_joint():
    """Slew limit: a target moves at most fraction * rating * ctrl_dt a step.

    The 100 Hz policy jumped its targets 0.47 rad in a step at p99, further
    than any joint can follow, and those jumps set off the front-foot slip
    that broke the strict gate.
    """
    step = _slew_step()
    # Far past the slew in both directions on alternate joints.
    request = [1.4 * (-1) ** i for i in range(12)]
    task = _target_task(request, slew=SLEW)
    task._pre_decimation_step()
    expected = step * torch.tensor([(-1.0) ** i for i in range(12)])
    torch.testing.assert_close(task.dof_pos_target[0], expected, atol=1e-6, rtol=0)

    # Works from the previous target, not from zero.
    previous = [0.5] * 12
    task = _target_task([1.4] * 12, previous=previous, slew=SLEW)
    task._pre_decimation_step()
    torch.testing.assert_close(task.dof_pos_target[0], 0.5 + step, atol=1e-6, rtol=0)

    # Small corrections -- what balancing actually asks for -- pass untouched.
    small = [0.02 * (-1) ** i for i in range(12)]
    task = _target_task(small, slew=SLEW)
    task._pre_decimation_step()
    torch.testing.assert_close(
        task.dof_pos_target[0], torch.tensor(small), atol=1e-6, rtol=0
    )


def test_the_clip_survives_the_slew_limit():
    """Clip first, then slew: both endpoints are inside the clip."""
    limit = Go2StandCfg.control.max_dof_pos_target
    task = _target_task([100.0] * 12, previous=[limit - 0.01] * 12, slew=SLEW)
    task._pre_decimation_step()
    assert task.dof_pos_target.max().item() <= limit + 1e-6


def test_the_low_pass_shrinks_step_to_step_dithering():
    """The Dec03 policy reversed its targets on 77% of steps, and each flip
    unloaded a front foot for about one control step. A +/-a alternation
    must come out at alpha / (2 - alpha) of its amplitude in steady state."""
    alpha = Go2StandCfg.control.target_filter_alpha
    a = 0.05
    task = _target_task([a] * 12, alpha=alpha)
    out = []
    for k in range(200):
        task.dof_pos_target[:] = a * (-1) ** k
        task._pre_decimation_step()
        out.append(task.dof_pos_target[0, 0].item())
        task.dof_pos_history[:, :12] = task.dof_pos_target
    steady = max(abs(x) for x in out[-10:])
    assert steady == pytest.approx(a * alpha / (2 - alpha), rel=1e-3)
    assert steady < 0.4 * a


def test_the_low_pass_is_the_course_deploys_moving_average():
    """go2_deploy smooths every policy output with its own moving average
    (DeployConfig.ema_time_const at ctrl_freq), so training must apply the
    very same one: same alpha, same recursion, the policy observing its
    output. A held command then reaches 90% in 22 steps (0.22 s)."""
    from go2_deploy.deploy_config import DeployConfig
    from go2_deploy.utility.import_custom_impl import load_custom_impl

    deploy = DeployConfig(load_custom_impl("go2stand"))
    alpha = Go2StandCfg.control.target_filter_alpha
    assert deploy.exp_moving_avg
    assert alpha == pytest.approx(deploy.ema_smoothing_factor, rel=1e-12)
    task = _target_task([0.1] * 12, alpha=alpha)
    for k in range(22):
        task.dof_pos_target[:] = 0.1
        task._pre_decimation_step()
        task.dof_pos_history[:, :12] = task.dof_pos_target
        if k == 20:
            assert task.dof_pos_target[0, 0].item() < 0.09
    assert task.dof_pos_target[0, 0].item() > 0.09


def test_the_low_pass_stays_inside_the_clip():
    limit = Go2StandCfg.control.max_dof_pos_target
    alpha = Go2StandCfg.control.target_filter_alpha
    task = _target_task([100.0] * 12, previous=[limit] * 12, alpha=alpha)
    task._pre_decimation_step()
    assert task.dof_pos_target.max().item() <= limit + 1e-6


def test_the_target_stays_off_the_joint_stops():
    """The Dec03_04 policy drove a rear calf into its -0.838 rad stop and
    rested it there; the grader's range check latches on the first touch."""
    margin = 0.05  # the 40 Hz configuration's; the course config is off
    edge = -0.838 - margin + 1.44
    task = _target_task([1.4] * 12, previous=[edge] * 12, margin=margin)
    # A calf posture at -1.44 with its stop at -0.838: 0.60 rad of room.
    task.dof_pos_limits = torch.tensor([[-2.7, -0.838]] * 12)
    task.default_dof_pos = torch.full((1, 12), -1.44)
    task._pre_decimation_step()
    absolute = task.dof_pos_target + task.default_dof_pos
    assert absolute.max().item() == pytest.approx(-0.838 - margin, abs=1e-6)

    # Inside the range, untouched.
    task = _target_task([0.3] * 12, previous=[0.3] * 12, margin=margin)
    task.dof_pos_limits = torch.tensor([[-2.7, -0.838]] * 12)
    task.default_dof_pos = torch.full((1, 12), -1.44)
    task._pre_decimation_step()
    torch.testing.assert_close(task.dof_pos_target, torch.full((1, 12), 0.3))


def _range_task(position, lower=-2.7, upper=-0.838):
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task.dof_pos = torch.tensor([[position]])
    task.dof_pos_limits = torch.tensor([[lower, upper]])
    return task


def test_resting_on_a_stop_is_charged_and_clearance_is_free():
    margin = Go2StandCfg.strict_gate.joint_range_margin
    reward = lambda q: _range_task(q)._reward_gate_joint_range().item()  # noqa: E731
    assert reward(-1.44) == 0.0
    assert reward(-0.838 - margin) == pytest.approx(0.0, abs=1e-6)
    assert reward(-0.838 - 0.5 * margin) == pytest.approx(-0.5, abs=1e-4)
    assert reward(-0.838) == pytest.approx(-1.0, abs=1e-6)
    # What the exploit actually did: 2-20 mrad PAST the stop.
    assert reward(-0.827) == pytest.approx(-1.0, abs=1e-6)
    # Both ends of the range.
    assert reward(-2.7 + 0.5 * margin) == pytest.approx(-0.5, abs=1e-4)


def test_control_is_the_course_deploys_on_2_ms_physics():
    """The policy runs inside the unmodified course deploy, so it trains at
    that deploy's rate and gains; physics near the 2 ms the released
    handstand was validated at. The decimation must be an integer or
    task_registry silently rounds the physics step."""
    from go2_deploy.deploy_config import DeployConfig
    from go2_deploy.utility.import_custom_impl import load_custom_impl

    deploy = DeployConfig(load_custom_impl("go2stand"))
    control = Go2StandCfg.control
    assert control.ctrl_frequency == deploy.ctrl_freq
    assert set(control.stiffness.values()) == {deploy.kp}
    assert set(control.damping.values()) == {deploy.kd}
    assert control.desired_sim_frequency % control.ctrl_frequency == 0
    sim_dt = 1.0 / control.desired_sim_frequency
    assert 0.0019 < sim_dt < 0.0022


def test_the_moving_average_bounds_the_actuation_penalties():
    """The reason the alive bonus does not have to cover them.

    Each penalty is a mean square of target differences. The clip keeps
    every target within C of the default, and the moving average moves the
    target at most alpha * 2C a step: s = 2 alpha C per joint bounds the
    one-step difference by s, the half two-step difference by s and the
    second difference by 2s -- a floor far tighter than the clip's (2C, C,
    4C) alone.

    Bounded, not small: at weights raised to charge chatter, a policy that
    slews every joint flat out every step pays about -10.5 per second. That
    corner is entirely the policy's own choice -- see the balance_alive
    comment -- and these very terms push it away from it.
    """
    w = Go2StandRunnerCfg().critic.reward.weights
    alpha = Go2StandCfg.control.target_filter_alpha
    s2 = (2.0 * alpha * Go2StandCfg.control.max_dof_pos_target) ** 2
    rate_floor = -(s2 + s2) * w.action_rate
    rate2_floor = -((2.0**2) * s2) * w.action_rate2

    c = Go2StandCfg.control.max_dof_pos_target
    assert rate_floor > -((2 * c) ** 2 + c**2) * w.action_rate, (
        "the moving average must be tighter than the clip"
    )
    assert rate_floor + rate2_floor > -12.0, (
        "the moving average no longer bounds the actuation penalties usefully"
    )
    # Big enough that excluding them from the positivity inequality is a
    # real decision rather than a rounding error.
    assert rate_floor + rate2_floor < -1.0


def test_smoothness_penalties_charge_chatter_not_motion():
    """The measured 100 Hz chatter must cost something; a smooth balance
    correction must cost almost nothing."""
    w = Go2StandRunnerCfg().critic.reward.weights
    task = Go2Stand.__new__(Go2Stand)
    task.num_actuators = 12
    dt = 1.0 / Go2StandCfg.control.ctrl_frequency

    def per_second(history):
        task.dof_pos_history = torch.tensor([history])
        return -(
            w.action_rate * task._reward_action_rate()
            + w.action_rate2 * task._reward_action_rate2()
        ).item()

    # Newest first: +a, -a, +a on every joint.
    chatter = per_second(12 * [0.05] + 12 * [-0.05] + 12 * [0.05])
    # A 1 rad/s sweep sampled at the control rate.
    sweep = per_second(12 * [2 * dt] + 12 * [dt] + 12 * [0.0])
    assert chatter > 0.3
    assert sweep < 0.05


def test_joint_speed_penalty_keeps_pulling_past_the_rating():
    """The inherited version clips the excess at 1 rad/s per joint, so past
    0.9 * rating + 1 it is a CONSTANT -- 15.1 rad/s for the calf, against
    measured speeds of 173. A constant is invisible to PPO at any weight,
    which is the failure that left front_feet_drift inert for 900
    iterations. This override has to keep pulling the whole way out."""
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task.dof_vel_limits = GO2_RATINGS.clone()
    task.dof_vel = torch.zeros(4, 12)

    # One calf joint swept well past its rating; the rest are at rest.
    for row, speed in enumerate((0.0, 20.0, 80.0, 173.0)):
        task.dof_vel[row, 2] = speed
    scores = task._reward_dof_vel_limits()

    assert scores[0].item() == pytest.approx(0.0), "a joint within rating is free"
    assert scores[1] > scores[2] > scores[3], "the tail must not go flat"
    # And it is a real push, not a rounding artefact, in the band the
    # inherited version flattens entirely.
    assert scores[1] - scores[3] > 0.2


def test_joint_speed_penalty_takes_the_max_not_the_mean():
    """One joint at eleven times its rating is the fault; averaging it
    against eleven well-behaved joints divides the signal by twelve. With the
    mean form the two measured policies read -0.001 and -0.036, both close
    enough to zero that no sane weight separates them."""
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task.dof_vel_limits = torch.tensor(4 * [30.1, 30.1, 15.7])

    task.dof_vel = torch.zeros(1, 12)
    task.dof_vel[0, 2] = 100.0
    one_bad = task._reward_dof_vel_limits().item()

    task.dof_vel = torch.full((1, 12), 100.0)
    all_bad = task._reward_dof_vel_limits().item()

    assert one_bad == pytest.approx(all_bad, rel=0.3), (
        "a single screaming joint must not be diluted by its quiet neighbours"
    )
    assert one_bad < -0.5


def test_com_speed_is_the_recoverable_brake_on_translation():
    """Calibrated against two measured policies, and the reason the weight
    moved to com_vel_xy rather than up on front_feet_drift.

    Drift measures accumulated displacement from a latched anchor, so it is a
    sunk cost: once the robot has walked 17 cm, stopping cannot win that
    reward back and walking 2.5 cm further costs 0.04. Speed is recoverable --
    the step it stops moving, it stops paying. A policy measured at iteration
    1000 walked at 0.116 m/s in a perfectly straight line and died on the
    drift termination in 100% of its episodes; a good one runs at 0.011.
    """
    weights = Go2StandRunnerCfg().critic.reward.weights
    good = _reward_task(com_vel=(0.011, 0.0, 0.0))._reward_com_vel_xy().item()
    walk = _reward_task(com_vel=(0.116, 0.0, 0.0))._reward_com_vel_xy().item()

    assert good > 0.85, "a policy holding still must sit near ceiling"
    assert walk < 0.0, "the measured walk must be clearly priced"
    # The gradient toward stopping has to be worth more than the drift term
    # gives up by going soft in its tail -- that is the whole point.
    assert (good - walk) * weights.com_vel_xy > 3.0

    # And it must still be recoverable at any displacement: the term reads
    # speed alone, so it cannot be a sunk cost the way drift is.
    assert _reward_com_vel_xy_is_speed_only()


def _reward_com_vel_xy_is_speed_only():
    """A stopped robot scores the same wherever it stopped."""
    near = _reward_task(com_vel=(0.0, 0.0, 0.0), drift=0.0)._reward_com_vel_xy()
    far = _reward_task(com_vel=(0.0, 0.0, 0.0), drift=10.0)._reward_com_vel_xy()
    return near.item() == pytest.approx(far.item())


def test_the_critic_can_see_what_ends_the_episode():
    """The defect that broke six runs of training.

    Since the drift termination was added, an episode ends on accumulated
    displacement from an anchor that latches mid-episode -- and neither the
    displacement nor the latch was in any observation. Two states identical
    to the critic then carry completely different returns, so it cannot fit
    the value function: measured value loss at iteration 400 went from 0.011
    before that change to 3.761 after. Advantages built on that are noise,
    and a policy with a noise gradient is driven by the entropy bonus, which
    is exactly where action_std stopped contracting.
    """
    obs = Go2StandRunnerCfg().critic.obs
    assert "foot_drift_obs" in obs, "the critic cannot see the drift that kills it"
    assert "drift_settled_obs" in obs, "nor whether the anchor has latched"

    # And the buffers must track the live anchor, not a stale one.
    task = _drift_task()
    _lean_to(task, 25.0)
    _place_feet(task, 0.40)
    task._settle_drift()
    assert task.foot_drift_obs[0, 0].item() == pytest.approx(0.0, abs=1e-6)
    assert task.drift_settled_obs[0, 0].item() == 0.0

    _lean_to(task, 1.0)
    task._settle_drift()
    assert task.drift_settled_obs[0, 0].item() == 1.0
    _place_feet(task, 0.55)
    task._settle_drift()
    assert task.foot_drift_obs[0, 0].item() == pytest.approx(0.15, abs=1e-5)

    # Scaled by the termination limit, so the critic reads a fraction of the
    # way to death rather than raw metres.
    assert Go2StandCfg.scaling.foot_drift_obs == pytest.approx(
        Go2StandCfg.termination.max_foot_drift
    )


# ------------ strict-gate hinges ----------------


def _gate_task(body_rate=0.0, slip=0.0, front_load=0.5):
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task._step_max_body_rate = torch.tensor([float(body_rate)])
    task._step_max_slip = torch.tensor([float(slip)])
    task._step_min_front_load = torch.tensor([float(front_load)])
    return task


@pytest.mark.parametrize(
    "name, inside, edge, outside",
    [
        # body rate, rad/s
        (
            "gate_body_rate",
            dict(body_rate=0.3),
            dict(body_rate=0.5),
            dict(body_rate=0.8),
        ),
        # loaded front-foot slip, m/s
        ("gate_foot_slip", dict(slip=0.03), dict(slip=0.05), dict(slip=0.08)),
        # lighter front foot, fraction of body weight
        (
            "gate_front_load",
            dict(front_load=0.3),
            dict(front_load=0.05),
            dict(front_load=0.02),
        ),
    ],
)
def test_gate_hinges_are_free_inside_and_charge_past_the_edge(
    name, inside, edge, outside
):
    reward = lambda **state: getattr(_gate_task(**state), f"_reward_{name}")().item()  # noqa: E731
    assert reward(**inside) == 0.0
    assert reward(**edge) == pytest.approx(0.0, abs=1e-6)
    assert reward(**outside) < -0.2, "must bite at the measured failure, not far out"


def test_gate_hinges_keep_pulling_through_a_fall():
    """Monotone all the way to the clamp, so a robot leaving the gate always
    has a gradient back -- a constant past the edge would be invisible."""
    rates = [0.6, 1.0, 1.5, 1.9]
    values = [_gate_task(body_rate=r)._reward_gate_body_rate().item() for r in rates]
    assert all(a > b for a, b in zip(values, values[1:]))
    slips = [0.06, 0.1, 0.15, 0.19]
    values = [_gate_task(slip=s)._reward_gate_foot_slip().item() for s in slips]
    assert all(a > b for a, b in zip(values, values[1:]))
    loads = [0.04, 0.03, 0.01, 0.0]
    values = [_gate_task(front_load=x)._reward_gate_front_load().item() for x in loads]
    assert all(a > b for a, b in zip(values, values[1:]))


def test_gate_thresholds_are_the_graders():
    """handstand_replay.strict_balance -- change them there, not here."""
    gate = Go2StandCfg.strict_gate
    assert gate.max_body_rate == 0.5
    assert gate.max_front_slip == 0.05
    assert gate.min_front_load == 0.05
    assert gate.max_rear_load == 0.02
    assert gate.max_front_force == 4.0
    assert gate.min_rear_clearance == 0.10
    assert gate.max_orientation == pytest.approx(math.radians(10.0))
    assert (gate.base_height, gate.com_height, gate.height_window) == (0.57, 0.56, 0.06)
    assert gate.max_com_speed == 0.25
    assert gate.max_support_error == 0.04


# ------------ sim-to-real errors ----------------


def _actuator_task(num_envs=1, delay=0, offset=0.0, strength=1.0):
    """A Go2Stand carrying what _compute_torques reads: 12 joints at zero,
    kp 60 / kd 3, previous target 0, new target 0.1 on every joint, five
    physics steps per control step."""
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task.cfg.control.decimation = 5
    task.num_envs = num_envs
    task.device = "cpu"
    task.num_actuators = 12
    task.num_dof = 12
    task.actuated_dof_indices = torch.arange(12)
    task.dof_pos = torch.zeros(num_envs, 12)
    task.dof_vel = torch.zeros(num_envs, 12)
    task.default_dof_pos = torch.zeros(1, 12)
    task.dof_vel_target = torch.zeros(num_envs, 12)
    task.tau_ff = torch.zeros(num_envs, 12)
    task.p_gains = torch.full((num_envs, 12), 60.0)
    task.d_gains = torch.full((num_envs, 12), 3.0)
    task.actuated_torque_limits = torch.tensor(4 * [23.7, 23.7, 45.43])
    task.torques = torch.zeros(num_envs, 12)
    task.dof_pos_history = torch.zeros(num_envs, 36)
    task.dof_pos_target = torch.full((num_envs, 12), 0.1)
    task._delay_substeps = torch.full((num_envs, 1), delay, dtype=torch.long)
    task._actuator_offset = torch.full((num_envs, 12), offset)
    task._motor_strength = torch.full((num_envs, 1), strength)
    task._substep = 0
    return task


def test_command_latency_holds_the_previous_target_for_the_delay():
    task = _actuator_task(delay=3)
    applied = []
    for substep in range(6):
        task._substep = substep
        applied.append(task._compute_torques()[0, 0].item())
    # Previous target 0 for three physics steps, then the new 0.1 (6 Nm).
    assert applied[:3] == [0.0, 0.0, 0.0]
    assert applied[3:] == pytest.approx([6.0, 6.0, 6.0])


def test_latency_past_one_control_step_reaches_two_targets_back():
    """20 ms at 100 Hz is two control steps: for a delay of 7 physics steps
    the target from two steps ago holds for 2 of them, the previous one for
    the next 5 -- here 0.05 and 0.08, then the new 0.1."""
    task = _actuator_task(delay=7)
    task.dof_pos_history[:, :12] = 0.08  # last step's target
    task.dof_pos_history[:, 12:24] = 0.05  # the one before
    applied = []
    for substep in range(5):
        task._substep = substep
        applied.append(task._compute_torques()[0, 0].item())
    assert applied == pytest.approx([3.0, 3.0, 4.8, 4.8, 4.8])


def test_no_latency_applies_the_new_target_at_once():
    task = _actuator_task(delay=0)
    assert task._compute_torques()[0, 0].item() == pytest.approx(6.0)


def test_the_motor_regulates_its_measured_angle():
    """An encoder reading 0.02 rad high makes the motor hold the joint 0.02
    low of where it was told -- the real effect of a zero offset."""
    task = _actuator_task(offset=0.02)
    assert task._compute_torques()[0, 0].item() == pytest.approx(60.0 * 0.08)


def test_motor_strength_scales_the_delivered_torque_after_the_limit():
    task = _actuator_task(strength=0.9)
    task.dof_pos_target.fill_(10.0)  # saturates every joint
    torques = task._compute_torques()[0]
    torch.testing.assert_close(torques, 0.9 * task.actuated_torque_limits)


def test_measured_gravity_is_biased_by_a_small_rotation():
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task.num_envs = 256
    task.num_dof = 12
    task.num_actuators = 12
    task.device = "cpu"
    task.actuated_dof_indices = torch.arange(12)
    task.cfg.sim_dt = 1.0 / Go2StandCfg.control.desired_sim_frequency
    target = torch.tensor(Go2StandCfg.reward_settings.target_projected_gravity)
    task.projected_gravity = target.repeat(256, 1)
    task.dof_pos_obs = torch.zeros(256, 12)
    task._init_sim2real_buffers()
    task._sample_sim2real(torch.ones(256, dtype=torch.bool))
    task._update_measurements()

    error = torch.acos(
        (task.projected_gravity_meas * task.projected_gravity).sum(1).clamp(max=1.0)
    )
    bias = Go2StandCfg.sim2real.attitude_bias
    assert error.max().item() <= math.sqrt(2) * bias + 1e-5
    assert error.mean().item() > 0.3 * bias, "the bias must actually be drawn"
    torch.testing.assert_close(
        task.projected_gravity_meas.norm(dim=1), torch.ones(256), atol=1e-5, rtol=0
    )
    offsets = task.dof_pos_meas - task.dof_pos_obs
    assert offsets.abs().max().item() <= Go2StandCfg.sim2real.joint_offset
    delays = task._delay_substeps
    assert delays.min().item() == 0
    assert (
        delays.max().item() * task.cfg.sim_dt
        <= Go2StandCfg.sim2real.max_command_delay + 1e-3
    )


def test_disabled_sim2real_leaves_the_robot_nominal():
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task.cfg.sim2real.enabled = False
    task.num_envs = 4
    task.num_dof = 12
    task.num_actuators = 12
    task.device = "cpu"
    task.projected_gravity = torch.randn(4, 3)
    task.dof_pos_obs = torch.randn(4, 12)
    task._init_sim2real_buffers()
    task._sample_sim2real(torch.ones(4, dtype=torch.bool))
    task._update_measurements()
    torch.testing.assert_close(task.projected_gravity_meas, task.projected_gravity)
    torch.testing.assert_close(task.dof_pos_meas, task.dof_pos_obs)
    assert (task._delay_substeps == 0).all() and (task._motor_strength == 1).all()


def test_the_ranges_cover_what_broke_the_released_controller_on_hardware():
    """Real-world sweep of the 67/100 controller: each of these alone failed
    most trials. Training must see at least that much of each."""
    s2r = Go2StandCfg.sim2real
    assert s2r.enabled
    assert s2r.attitude_bias >= 0.002
    assert s2r.max_command_delay >= 0.002
    assert s2r.joint_offset >= 0.003
    assert s2r.motor_strength_range[0] <= 0.95
    low, high = Go2StandCfg.domain_randomization.startup.contact_friction_range
    assert low <= 0.9 and high >= 1.1 - 1e-9


# -- the stepping-allowed gate -------------------------------------------------


def _fast_gate_task(front=(0.5, 0.5), slip=0.0, body_rate=0.0, joint_speed=0.0):
    """One env, bodies 0 base, 1-2 front feet, 3-4 rear feet: the state
    _track_strict_gate_substep reads."""
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task.num_envs = 1
    task.device = "cpu"
    task._backend = SimpleNamespace(link_mass=torch.full((1, 5), 1.0 / 9.81))
    task.contact_forces = torch.zeros(1, 5, 3)
    task.contact_forces[0, 1, 2], task.contact_forces[0, 2, 2] = front
    task.front_feet_indices = torch.tensor([1, 2])
    task.rear_feet_indices = torch.tensor([3, 4])
    task._non_foot_bodies = torch.tensor([0])
    task.root_states = torch.zeros(1, 13)
    task.root_states[0, 10] = body_rate
    task._contact_point_speed = lambda feet: torch.full((1, 2), float(slip))
    task.dof_vel_limits = torch.full((12,), 30.0)
    task.dof_vel = torch.full((1, 12), joint_speed * 30.0)
    task.dof_pos = torch.zeros(1, 12)
    task.dof_pos_limits = torch.tensor([[-3.0, 3.0]] * 12)
    task._step_max_body_rate = torch.zeros(1)
    task._step_max_slip = torch.zeros(1)
    task._step_min_front_load = torch.ones(1)
    task._step_fast_ok = torch.ones(1, dtype=torch.bool)
    task._step_fast_ok_stepping = torch.ones(1, dtype=torch.bool)
    task._step_max_joint_speed = torch.zeros(1)
    task._open_gate_step()
    task._track_strict_gate_substep()
    return task


def test_a_lifted_front_foot_fails_the_strict_gate_but_not_the_stepping_one():
    both = _fast_gate_task(front=(0.5, 0.5))
    assert both._step_fast_ok.item() and both._step_fast_ok_stepping.item()
    lifted = _fast_gate_task(front=(0.9, 0.0))
    assert not lifted._step_fast_ok.item()
    assert lifted._step_fast_ok_stepping.item()


def test_the_stepping_gate_ignores_slip_but_not_the_rest():
    assert _fast_gate_task(slip=0.3)._step_fast_ok_stepping.item()
    assert not _fast_gate_task(slip=0.3)._step_fast_ok.item()
    airborne = _fast_gate_task(front=(0.0, 0.0))
    assert not airborne._step_fast_ok_stepping.item()
    spinning = _fast_gate_task(body_rate=0.8)
    assert not spinning._step_fast_ok_stepping.item()


def test_the_fastest_joint_is_tracked_as_a_fraction_of_its_rating():
    task = _fast_gate_task(joint_speed=0.6)
    assert task._step_max_joint_speed.item() == pytest.approx(0.6)


def test_rear_calf_noise_is_capped_but_balance_joints_are_not():
    """max_noise_std sits at init_noise_std: the cap only stops growth."""
    assert Go2StandRunnerCfg.actor.max_noise_std == pytest.approx(
        Go2StandRunnerCfg.actor.init_noise_std
    )


# ------------ joint stops end the episode ----------------


def test_resting_on_a_joint_stop_is_measured_and_ends_the_episode():
    """Dec06_00-54-58_ folded the front thighs onto their stops and rested
    there forever; a joint within min_joint_clearance of a stop terminates."""
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task.dof_pos_limits = torch.tensor([[-1.57, 3.49], [-2.72, -0.84]])
    task.dof_pos = torch.tensor([[-1.0, -1.5], [-1.565, -1.5], [-1.0, -0.83]])
    clearance = task._joint_clearance()
    assert clearance.tolist() == pytest.approx([0.57, 0.005, -0.01], abs=1e-5)
    limit = Go2StandCfg.termination.min_joint_clearance
    assert (clearance < limit).tolist() == [False, True, True]
    assert 0.0 < limit < Go2StandCfg.strict_gate.joint_range_margin


def test_a_non_foot_body_on_the_ground_is_contact():
    """Dec06_01-20-06_ stood on its head and shins for 3000 iterations."""
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task._non_foot_bodies = torch.tensor([0, 1])  # trunk, head; body 2 a foot
    forces = torch.zeros(3, 3, 3)
    forces[1, 1, 2] = 50.0  # head on the ground
    forces[2, 2, 2] = 150.0  # only the foot
    task.contact_forces = forces
    assert task._non_foot_contact().tolist() == [False, True, False]


def test_the_height_floor_spares_any_lean_the_attitude_limit_allows():
    limit = Go2StandCfg.termination.min_com_height
    gate = Go2StandCfg.strict_gate
    assert limit < gate.com_height - 2 * gate.height_window
    chord = Go2StandCfg.termination.max_attitude_error
    lean = 2.0 * math.asin(0.5 * chord)
    assert gate.com_height * math.cos(lean) > limit


# ------------ hand-over starts ----------------


def _handover_data():
    import json
    import os

    path = os.path.join(os.path.dirname(__file__), Go2StandCfg.handover_starts.file)
    with open(path) as f:
        return json.load(f)


def test_the_recorded_hand_over_states_are_well_formed():
    data = _handover_data()
    states = torch.tensor(data["state"])
    stage = torch.tensor(data["stage"])
    assert states.shape == (len(stage), 13 + 3 * 12)
    assert len(stage) > 500
    starts = Go2StandCfg.handover_starts
    assert starts.min_stage <= Go2StandCfg.kickup.handover_stage <= starts.max_stage
    used = (stage >= starts.min_stage) & (stage <= starts.max_stage)
    assert used.sum() > 300
    # unit quaternions, scalar last, near the handstand attitude
    quat = states[:, 3:7]
    assert torch.allclose(quat.norm(dim=1), torch.ones(len(quat)), atol=1e-3)
    pitch = 2.0 * torch.atan2(quat[:, 1], quat[:, 3])
    assert (pitch - HANDSTAND_PITCH).abs().max() < 0.8
    # the base above the front feet, not beside them
    assert states[:, 2].min() > 0.4
    assert states[:, :2].abs().max() < 0.3
    # what makes them worth training on: rear legs still swinging
    rear_thigh_speed = states[:, 13 + 12 + 7].abs()
    assert rear_thigh_speed.median() > 2.0


def test_hand_over_starts_take_non_exam_envs_and_keep_the_filter_state():
    task = Go2Stand.__new__(Go2Stand)
    task.cfg = Go2StandCfg()
    task.cfg.handover_starts.fraction = 1.0
    task.num_envs, task.device, task.num_actuators = 4, "cpu", 12
    task._pendulum = SimpleNamespace(pivot_x=0.25)
    task.exam_env_mask = torch.tensor([True, False, False, False])
    state = torch.arange(49, dtype=torch.float) / 100.0
    task._handover_states = state.unsqueeze(0)
    task._from_handover = torch.zeros(4, dtype=torch.bool)
    task._handover_target = torch.zeros(4, 12)
    task.root_states = torch.zeros(4, 13)
    task.dof_pos = torch.zeros(4, 12)
    task.dof_vel = torch.zeros(4, 12)
    reset = torch.tensor([True, True, True, False])
    task._start_from_handover(reset)
    assert task._from_handover.tolist() == [False, True, True, False]
    assert task.root_states[1, 0].item() == pytest.approx(0.25)  # x + pivot
    assert task.root_states[1, 1:13].tolist() == pytest.approx(state[1:13].tolist())
    assert task.dof_pos[2].tolist() == pytest.approx(state[13:25].tolist())
    assert task.dof_vel[2].tolist() == pytest.approx(state[25:37].tolist())
    assert task._handover_target[1].tolist() == pytest.approx(state[37:].tolist())
    assert task.root_states[0].abs().sum() == 0  # exam env untouched
    assert task.root_states[3].abs().sum() == 0  # not reset
