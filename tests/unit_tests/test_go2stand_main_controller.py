"""go2stand end to end in the course's own MainController._control_loop.

experiments/go2_kickup/deploy_sim.DeployedGo2 runs the unmodified deploy loop
(custom buffers, observation builder, RLController, moving average, LowCmd_)
against MuJoCo, with the Unitree SDK replaced by stand-ins. With an
untrained network the robot cannot hold the handstand, but everything up to
the hand-over is the deploy's and the kick-up's own: A starts the crouch, B
starts the kick, the policy takes over inside its stage.
"""

import pytest
import torch

from experiments.go2_kickup.deploy_sim import DeployedGo2, export_untrained
from go2_deploy.policy_bundle import load_bundle


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("bundle"))
    export_untrained(path, policy_stage=8)
    return load_bundle(path)


def test_a_then_b_kicks_up_and_hands_over(bundle):
    policy, cfg = bundle
    sim = DeployedGo2(policy, cfg)
    sim.press_a()
    phases = {}
    with torch.no_grad():
        while sim.t < 5.5:
            sim.press_b(2.6 <= sim.t < 2.7)
            sim.tick()
            phases.setdefault(sim.phase, sim.t)
    assert phases["STANCE"] < 0.02
    assert 2.6 <= phases["KICK"] < 2.7
    assert "BALANCE" in phases
    assert sim.stage() <= 8 or phases["BALANCE"] - phases["KICK"] > 1.5


def test_without_b_it_only_crouches(bundle):
    policy, cfg = bundle
    sim = DeployedGo2(policy, cfg)
    sim.press_a()
    with torch.no_grad():
        while sim.t < 4.0:
            sim.tick()
    assert sim.phase == "STANCE"
    assert abs(sim.pitch_and_rate()[0]) < 0.1  # still on four feet
