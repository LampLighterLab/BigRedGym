"""Prediction capture must not alias or advance the evaluator."""

import pytest
import torch


def test_model_description_is_owned(mujoco_cpu_backend):
    backend = mujoco_cpu_backend
    description = backend.describe_prediction_model()
    assert not description.native_snapshot_supported
    assert description.model.nq == backend.num_dof
    assert description.canonical_to_native_dof == (0,)
    original = backend.describe_prediction_model().model.body_mass.copy()
    description.model.body_mass[:] = 123
    assert (backend.describe_prediction_model().model.body_mass == original).all()


@pytest.mark.warp
def test_capture_order_ownership_and_reset(mujoco_warp_backend):
    backend = mujoco_warp_backend
    device = backend.device
    backend.dof_pos[:, 0] = torch.tensor([0.1, 0.2, 0.3, 0.4], device=device)
    backend.reset_state(torch.ones(4, dtype=torch.bool, device=device))
    ids = torch.tensor([3, 1, 3], device=device)
    before = backend.dof_state.clone()
    snapshot = backend.capture_prediction_state(ids)
    assert backend.describe_prediction_model().native_snapshot_supported
    torch.testing.assert_close(snapshot.integration["qpos"][:, 0], before[ids, 0])
    torch.testing.assert_close(backend.dof_state, before)
    assert all(x.shape[0] == 3 for x in snapshot.model_parameters.values())
    snapshot.integration["qpos"].zero_()
    snapshot.model_parameters["body_mass"].zero_()
    snapshot.env_ids.zero_()
    torch.testing.assert_close(backend.dof_state, before)
    assert ids.tolist() == [3, 1, 3]
    backend.dof_pos[1] = 0.7
    backend.reset_state(torch.tensor([False, True, False, False], device=device))
    updated = backend.capture_prediction_state(ids)
    torch.testing.assert_close(
        updated.integration["qpos"][:, 0],
        torch.tensor([0.4, 0.7, 0.4], device=device),
    )
    assert updated.model_parameters["body_mass"].sum() > 0


@pytest.mark.warp
def test_capture_rejects_invalid_index_schema(mujoco_warp_backend):
    backend = mujoco_warp_backend
    with pytest.raises(ValueError, match="int64 vector"):
        backend.capture_prediction_state(torch.zeros(2, device=backend.device))
    with pytest.raises(ValueError, match="int64 vector"):
        backend.capture_prediction_state(torch.zeros(2, dtype=torch.long))


@pytest.mark.warp
def test_randomized_export_reproduces_one_native_step():
    import warp as wp

    from gym.envs.base.mujoco_warp_backend import MuJocoWarpBackend
    from tests.unit_tests.test_domain_randomization import _link_mass_cfg

    source, prediction = MuJocoWarpBackend(), MuJocoWarpBackend()
    try:
        source.setup(_link_mass_cfg(), num_envs=2, device="cuda:0")
        prediction.setup(_link_mass_cfg(), num_envs=3, device="cuda:0")
        ids = torch.tensor([1, 0, 1], device="cuda:0")
        scales = torch.ones(2, source.num_bodies, device="cuda:0")
        scales[1] = 1.7
        source.set_link_mass_scale(torch.arange(2, device="cuda:0"), scales)
        source.dof_pos[:] = 0.3
        source.reset_state(torch.ones(2, dtype=torch.bool, device="cuda:0"))
        captured = source.capture_prediction_state(ids)
        mass = captured.model_parameters["body_mass"]
        assert not torch.equal(mass[0], mass[1])
        torch.testing.assert_close(mass[0], mass[2])
        # A native consumer oracle: copy the documented inventory, not all
        # backend attributes. Production task prediction is a separate gate.
        for name, value in captured.integration.items():
            wp.to_torch(getattr(prediction._d, name)).copy_(value)
        for name, value in captured.model_parameters.items():
            target = wp.to_torch(getattr(prediction._m, name))
            target.copy_(value[:1] if target.shape[0] == 1 else value)
        before = source.dof_state.clone()
        torques = torch.tensor([[0.4], [-0.2]], device="cuda:0")
        prediction.step(torques[ids])
        torch.testing.assert_close(source.dof_state, before)
        source.step(torques)
        expected = source.capture_prediction_state(ids)
        actual = prediction.capture_prediction_state(torch.arange(3, device="cuda:0"))
        for name in ("qpos", "qvel"):
            torch.testing.assert_close(
                actual.integration[name],
                expected.integration[name],
                atol=1e-6,
                rtol=1e-5,
            )
    finally:
        prediction.close()
        source.close()
