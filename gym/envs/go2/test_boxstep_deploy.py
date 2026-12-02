# AI-assisted: checks that the self-contained deploy file
# go2_deploy/custom_implementation/go2boxstep.py (which may not import our
# env/config files) stays identical to what the policy was trained with.
import importlib.util
import types
from pathlib import Path

import pytest
import torch

from gym.envs.go2 import boxstep_reference as reference
from gym.envs.go2.go2boxstep_config import Go2BoxStepCfg, Go2BoxStepRunnerCfg

DEPLOY_FILE = (
    Path(__file__).resolve().parents[3]
    / "go2_deploy"
    / "custom_implementation"
    / "go2boxstep.py"
)


@pytest.fixture(scope="module")
def deploy():
    spec = importlib.util.spec_from_file_location("go2boxstep_deploy", DEPLOY_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_settings_match_training_config(deploy):
    settings = Go2BoxStepCfg.boxstep
    low, high = settings.tempo_bpm_range
    assert low <= deploy.TEMPO_BPM <= high
    low, high = settings.step_size_range
    assert low <= deploy.STEP_SIZE_M <= high
    assert deploy.SWING_FRACTION == pytest.approx(settings.swing_fraction)
    assert deploy.STANDING_HEIGHT_M == pytest.approx(settings.standing_height_m)
    assert deploy.SWING_CLEARANCE_M == pytest.approx(settings.swing_clearance_m)
    assert deploy.FORWARD_BACK_CLEARANCE_M == pytest.approx(
        settings.forward_back_clearance_m
    )
    assert deploy.COMMAND_LIFT_GAIN == pytest.approx(settings.command_lift_gain)
    assert deploy.STANCE_PUSH_M == pytest.approx(settings.stance_push_m)
    assert deploy.COMMAND_STEP_GAIN == pytest.approx(settings.command_step_gain)
    assert deploy.SWING_REACH_FRACTION == pytest.approx(settings.swing_reach_fraction)
    assert deploy.SWING_LIFT_FRACTION == pytest.approx(settings.swing_lift_fraction)
    assert deploy.BEAT_IS_FORWARD_BACK == reference.BEAT_IS_FORWARD_BACK.tolist()
    assert deploy.BEAT_IS_TROT == reference.BEAT_IS_TROT.tolist()
    assert deploy.BODY_WINDOW_FRACTION == pytest.approx(reference.BODY_WINDOW_FRACTION)
    assert deploy.BEAT_LEADS_WITH_LEFT == reference.BEAT_LEADS_WITH_LEFT.tolist()
    assert deploy.BEATS_PER_BOX == reference.BEATS_PER_BOX


def test_observation_layout_and_scaling_match_training(deploy):
    config = deploy.Go2BoxStepDeploy
    assert config.obs_vector == list(Go2BoxStepRunnerCfg.actor.obs)
    assert config.default_dof_pos == 12 * [0.0]
    for name in config.obs_vector + ["dof_pos_target"]:
        trained = getattr(Go2BoxStepCfg.scaling, name, 1.0)
        deployed = getattr(config.DeployScaling, name, 1.0)
        torch.testing.assert_close(
            torch.tensor(deployed, dtype=torch.float64),
            torch.tensor(trained, dtype=torch.float64),
        )


def test_reference_angles_match_training_reference(deploy):
    beat_period_s = 60.0 / deploy.TEMPO_BPM
    times = torch.linspace(0.0, 2 * reference.BEATS_PER_BOX * beat_period_s, 1201)
    trained = reference.compute_reference_joint_angles(
        times.double(),
        torch.full_like(times, beat_period_s).double(),
        deploy.SWING_FRACTION,
        torch.full_like(times, deploy.STEP_SIZE_M).double(),
        deploy.STANDING_HEIGHT_M,
        deploy.SWING_CLEARANCE_M,
        deploy.FORWARD_BACK_CLEARANCE_M,
        deploy.COMMAND_LIFT_GAIN,
        deploy.STANCE_PUSH_M,
        deploy.COMMAND_STEP_GAIN,
        deploy.SWING_REACH_FRACTION,
        deploy.SWING_LIFT_FRACTION,
    )
    deployed = torch.stack(
        [deploy.compute_reference_angles(t) for t in times.tolist()]
    ).double()
    torch.testing.assert_close(deployed, trained, atol=1e-5, rtol=0)


def test_clock_observations_match_training(deploy):
    beat_period_s = 60.0 / deploy.TEMPO_BPM
    controller = types.SimpleNamespace(tempo_bpm=deploy.TEMPO_BPM)
    config = deploy.Go2BoxStepDeploy
    for t in torch.linspace(0.0, reference.BEATS_PER_BOX * beat_period_s, 301):
        controller.beat_time = float(t)
        beat_index, beat_fraction = reference.compute_beat_state(
            t.reshape(1).double(), torch.tensor([beat_period_s]).double()
        )
        torch.testing.assert_close(
            config._get_obs_beat_clock(controller, None).double(),
            reference.compute_beat_clock(beat_fraction)[0].double(),
            atol=1e-5,
            rtol=0,
        )
        torch.testing.assert_close(
            config._get_obs_beat_of_box(controller, None),
            reference.compute_beat_of_box(beat_index)[0],
        )
