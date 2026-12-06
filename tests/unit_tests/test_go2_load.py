import math
from types import SimpleNamespace

import mujoco
import pytest
import torch

from gym.envs.base.mujoco_cpu_backend import MuJocoCPUBackend
from gym.envs.go2.go2_load import Go2Load
from gym.utils.task_registry import task_registry


def test_mujoco_parent_reaction_reports_force_on_parent():
    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <worldbody>
            <body name="hip" pos="0 0 1"><geom size=".1" mass="1"/></body>
          </worldbody>
        </mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    mujoco.mj_rnePostConstraint(model, data)
    backend = MuJocoCPUBackend()
    backend._datas = [data]
    backend._canonical_to_native_body_np = torch.tensor([1]).numpy()
    backend._contact_forces_t = torch.zeros(1, 1, 3)
    # The suspended child pulls down on its parent under gravity.
    torch.testing.assert_close(
        backend.parent_reaction_forces(torch.tensor([0])),
        torch.tensor([[[0., 0., -9.81]]]),
    )


def test_load_uses_torso_z_with_signed_hip_reaction():
    # A 90-degree pitch makes torso +Z point along world +X.
    env = SimpleNamespace(
        base_quat=torch.tensor([[0., math.sqrt(.5), 0., math.sqrt(.5)]]),
        feet_indices=torch.arange(4),
        hip_indices=torch.arange(4),
        contact_forces=torch.tensor([[[0., 0., 9.81]] * 4]),
        _backend=SimpleNamespace(
            link_mass=torch.ones(1, 1),
            parent_reaction_forces=lambda _: torch.tensor([[[4.905, 0., 0.]] * 4]),
        ),
        cfg=SimpleNamespace(load_training=SimpleNamespace(source="hip")),
    )
    torch.testing.assert_close(Go2Load._vertical_grndforce(env), torch.full((1, 4), .5))
    env.cfg.load_training.source = "foot"
    torch.testing.assert_close(Go2Load._vertical_grndforce(env), torch.zeros(1, 4), atol=1e-6, rtol=0)


@pytest.mark.parametrize("task", ["go2hipload", "go2footload"])
def test_per_leg_commands_survive_reset_and_select_reward_signal(task):
    import gym.envs  # noqa: F401

    cfg, train_cfg = task_registry.get_cfgs(task)
    cfg.seed = 123
    cfg.env.num_envs = 1
    task_registry.convert_frequencies_to_params(cfg, train_cfg)
    env = task_registry.make_env(task, cfg, device="cpu", headless=True, backend="mujoco")
    try:
        before = env.phase.clone()
        velocity = (-0.5, 0.2, -0.3)
        offsets = (0., 3., 3.2, 0.1)
        peaks = (0.42, 0.47, 0.53, 0.58)
        initial_cadence = env.gait_phase_controller.frequency.clone()
        cadence = 0.8 if initial_cadence.item() > 1.2 else 1.6
        env.set_motion_commands(velocity, offsets, peaks, cadence_hz=cadence)
        torch.testing.assert_close(env.gait_phase_controller.frequency, initial_cadence)
        torch.testing.assert_close(env.phase, before)
        env.gait_phase_controller.advance(0.02)
        assert (env.gait_phase_controller.frequency - initial_cadence).abs().item() == pytest.approx(0.01, abs=1e-6)
        env.reset()
        assert env.gait_phase_controller.frequency.item() == pytest.approx(cadence)
        for _ in range(15):
            env.step()
        torch.testing.assert_close(env.commands, torch.tensor([velocity]))
        torch.testing.assert_close(env.peak_force_command, torch.tensor([peaks]))
        torch.testing.assert_close(env.gait_phase_controller.offsets, torch.tensor([offsets]))
        expected = env.hip_reaction_load if task == "go2hipload" else env.foot_contact_load
        torch.testing.assert_close(env.measured_grf, expected.clamp(-3, 3))
        assert not torch.allclose(env.hip_reaction_load, env.foot_contact_load)
        assert torch.isfinite(env._reward_force_vertical_tracking()).all()
    finally:
        env._backend.close()



def test_walk_profile_has_three_scheduled_stance_feet():
    from gym.envs.go2.gait_phase_controller import GAIT_OFFSETS
    from gym.envs.go2.go2_oscillators import desired_force

    cycle = (torch.arange(200) + 0.5) * (2 * math.pi / 200)
    phase = (cycle[:, None] + torch.tensor(GAIT_OFFSETS["walk"])).remainder(2 * math.pi)
    env = SimpleNamespace(
        phase=phase,
        cfg=SimpleNamespace(load_training=SimpleNamespace(stance_fraction=0.75)),
    )
    targets = desired_force(Go2Load._force_profile_phase(env), 0.5)
    assert torch.all((targets > 0).sum(dim=-1) == 3)
    assert targets.max().item() == pytest.approx(0.5, abs=1e-4)
    assert targets.sum(dim=-1).mean().item() == pytest.approx(3 / math.pi, abs=1e-4)


def test_load_keyboard_preserves_starting_command_and_changes_selected_leg():
    from gym.utils.interfaces.go2_load_keyboard import Go2LoadKeyboard

    cfg, train_cfg = task_registry.get_cfgs("go2hipload")
    cfg.seed = 123
    cfg.env.num_envs = 1
    task_registry.convert_frequencies_to_params(cfg, train_cfg)
    env = task_registry.make_env(
        "go2hipload", cfg, device="cpu", headless=True, backend="mujoco",
    )
    try:
        env.set_motion_commands([0.5, 0, 0], [0, math.pi, 0, 0], [0.5] * 4, cadence_hz=0.8)
        keyboard = Go2LoadKeyboard(env)
        callback = env._backend._viewer_key_callback
        for key in "[2=.]K":
            callback(ord(key))
        assert env.commands[0, 0].item() == pytest.approx(0.5)
        keyboard.apply_pending()
        assert env.commands[0, 0].item() == pytest.approx(0.45)
        assert env.gait_phase_controller.desired_frequency.item() == pytest.approx(0.9)
        assert env.gait_phase_controller.offsets[0, 1].item() == pytest.approx(math.radians(185))
        torch.testing.assert_close(env.peak_force_command, torch.tensor([[.5, .52, .5, .5]]))
        callback(ord("0"))
        keyboard.apply_pending()
        assert not env.commands.any()
    finally:
        env._backend.close()
