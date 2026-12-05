"""Go2Height evaluation metrics expose bias, overshoot, slow settling, and falls."""

import numpy as np
import pytest
import torch

from gym.envs.go2.go2height import Go2Height
from gym.envs.go2.go2height_config import Go2HeightCfg, Go2HeightRunnerCfg
from gym.utils.task_registry import select_backend, task_registry
from scripts.evaluate_go2height import run_schedule, schedule_steps, summarize

DT = 0.02
CRITERIA = {
    "settle_window_s": 2.0,
    "settle_fraction": 0.05,
    "success_rmse_m": 0.02,
    "max_tilt_deg": 20.0,
}


def ideal_trace():
    """A tracker whose base height equals the observed command at every sample."""
    commands, boundaries = schedule_steps(DT)
    command = np.concatenate(([commands[0]], commands))
    samples = len(command)
    return {
        "command_m": command,
        "base_height_m": command.copy(),
        "failed": np.zeros(samples, dtype=bool),
        "tilt_deg": np.full(samples, 1.0),
        "roll_deg": np.zeros(samples),
        "pitch_deg": np.zeros(samples),
    }, boundaries


def transitions(metrics):
    return metrics["segments"][1:]


def test_schedule_switches_at_the_protocol_times():
    commands, boundaries = schedule_steps(DT)
    assert boundaries == [0, 200, 400, 600, 800, 1000]
    assert commands[[0, 199, 200, 399, 400, 600, 800, 999]].tolist() == [
        0.38,
        0.38,
        0.15,
        0.15,
        0.38,
        0.15,
        0.38,
        0.38,
    ]


def test_ideal_tracking_meets_every_requirement():
    trace, boundaries = ideal_trace()
    metrics = summarize(trace, boundaries, DT, CRITERIA)
    assert metrics["overall_rmse_m"] == 0.0
    assert metrics["steady_state_rmse_m"] == 0.0
    assert metrics["successful_transitions"] == metrics["transitions"] == 4
    assert all(metrics["requirements"].values())
    for segment in transitions(metrics):
        assert segment["overshoot_m"] == 0.0
        assert segment["settling_time_s"] == pytest.approx(DT)
        assert segment["time_to_90_percent_s"] == pytest.approx(DT)


def test_overshoot_and_settling_follow_the_direction_of_each_step():
    trace, boundaries = ideal_trace()
    # Overshoot by 2 cm past every new target for the first second, both up
    # and down, then track exactly.
    for start in boundaries[1:-1]:
        step = trace["command_m"][start + 1] - trace["command_m"][start]
        trace["base_height_m"][start + 1 : start + 51] += np.sign(step) * 0.02

    metrics = summarize(trace, boundaries, DT, CRITERIA)

    for segment in transitions(metrics):
        assert segment["overshoot_m"] == pytest.approx(0.02)
        assert segment["overshoot_percent"] == pytest.approx(100 * 0.02 / 0.23)
        # The band is 5% of 0.23 m; the last sample outside it is at 1.00 s.
        assert segment["settling_band_m"] == pytest.approx(0.0115)
        assert segment["settling_time_s"] == pytest.approx(1.02)
    assert metrics["max_abs_error_m"] == pytest.approx(0.02)
    assert metrics["steady_state_rmse_m"] == pytest.approx(0.0)
    assert all(metrics["requirements"].values())


def test_a_robot_that_cannot_crouch_fails_the_low_target_only():
    trace, boundaries = ideal_trace()
    low = trace["command_m"] == 0.15
    trace["base_height_m"][low] = 0.20

    metrics = summarize(trace, boundaries, DT, CRITERIA)

    requirements = metrics["requirements"]
    assert not requirements["reaches_low_target"]
    assert requirements["reaches_high_target"]
    assert not requirements["completes_two_cycles"]
    assert requirements["stable_throughout"]
    down, up = transitions(metrics)[0], transitions(metrics)[1]
    assert down["steady_state_mean_error_m"] == pytest.approx(0.05)
    assert down["settling_time_s"] is None
    assert down["overshoot_m"] == 0.0
    assert up["reached_target"]
    assert metrics["successful_transitions"] == 2


def test_a_fall_fails_every_later_transition_and_the_survival_gate():
    trace, boundaries = ideal_trace()
    trace["failed"][500:] = True

    metrics = summarize(trace, boundaries, DT, CRITERIA)

    assert not metrics["survived"]
    assert metrics["first_failure_s"] == pytest.approx(10.0)
    assert [s["reached_target"] for s in transitions(metrics)] == [
        True,
        False,
        False,
        False,
    ]
    assert not any(
        metrics["requirements"][key]
        for key in ("reaches_high_target", "completes_two_cycles", "stable_throughout")
    )


def test_excessive_tilt_fails_stability_without_a_fall():
    trace, boundaries = ideal_trace()
    trace["tilt_deg"][300] = 25.0
    metrics = summarize(trace, boundaries, DT, CRITERIA)
    assert metrics["survived"]
    assert not metrics["requirements"]["stable_throughout"]
    assert metrics["requirements"]["completes_two_cycles"]


class ZeroActionRunner:
    """Holds the nominal posture; records the height command it observed."""

    def __init__(self, env):
        self.env = env
        self.actor_cfg = {"actions": ["dof_pos_target"]}
        self.observed = []
        self.observed_velocity = []

    def get_inference_actions(self):
        self.observed.append(self.env.base_height_command.clone())
        self.observed_velocity.append(self.env.commands.clone())
        return torch.zeros(self.env.num_envs, self.env.num_actuators)

    def set_actions(self, names, actions):
        self.env.set_states(names, actions)


def test_schedule_runner_pins_commands_and_never_resets():
    cfg, runner_cfg = Go2HeightCfg(), Go2HeightRunnerCfg()
    cfg.seed = 5
    cfg.env.num_envs = 2
    cfg.push_robots.toggle = False
    cfg.domain_randomization.startup.contact_friction_range = None
    cfg.domain_randomization.startup.link_mass_scale_range = None
    cfg.domain_randomization.episode.scale_ranges = {}
    # Fire the periodic sampler inside the run; pinning must hide it.
    cfg.commands.resampling_time = 0.2
    task_registry.convert_frequencies_to_params(cfg, runner_cfg)
    backend = select_backend(cfg, "cpu", "mujoco")
    try:
        env = Go2Height(cfg, "cpu", True, backend)
        runner = ZeroActionRunner(env)
        commands = np.array(15 * [0.38] + 15 * [0.15])

        trace = run_schedule(env, runner, commands, 2.0, [0.0, np.pi])

        assert trace["base_height_m"].shape == (31, 2)
        assert trace["command_m"][:, 0].tolist() == [0.38] + commands.tolist()
        observed = torch.stack(runner.observed)[:, :, 0].numpy()
        np.testing.assert_allclose(observed, np.tile(commands[:, None], 2), atol=1e-7)
        assert torch.all(torch.stack(runner.observed_velocity) == 0.0)
        assert torch.all(env.phase_frequency == 2.0)
        # Never reset: the episode counter advanced once per control step.
        assert torch.all(env.episode_length_buf == len(commands))
        np.testing.assert_array_equal(
            trace["failed"][-1], np.logical_or.reduce(trace["base_contact"][1:])
        )
        assert np.isnan(trace["max_abs_action"][0]).all()
        assert (trace["max_abs_action"][1:] == 0.0).all()
    finally:
        backend.close()
