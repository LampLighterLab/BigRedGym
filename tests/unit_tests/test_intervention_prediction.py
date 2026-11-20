"""Real Go2Trot prediction gates, separate from analytic controller tests."""

import copy

import pytest
import torch


def test_mjx_prediction_config_validation():
    from learning.intervention.dynamics.mjx import MJXPredictionConfig

    from scripts.test_intervention import parser

    assert MJXPredictionConfig().dtype == "float32"
    assert parser().get_default("mjx_dtype") == "float32"
    assert MJXPredictionConfig().solver_tolerance is None
    for dtype in ("float16", "double"):
        with pytest.raises(ValueError):
            MJXPredictionConfig(dtype=dtype)
    for tolerance in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            MJXPredictionConfig(solver_tolerance=tolerance)


@pytest.mark.warp
@pytest.mark.parametrize("dtype,scale", [("float64", 10), ("float32", 1)])
def test_mjx_prediction_precision_and_tolerance(dtype, scale):
    jax = pytest.importorskip("jax")
    import numpy as np
    from learning.intervention.dynamics.metadata import model_hash
    from learning.intervention.dynamics.mjx import MJXModel, MJXPredictionConfig
    from learning.intervention.helpers.observations import Go2TrotAdapter

    env, names = make_go2(1)
    try:
        with jax.enable_x64(True):
            adapter = Go2TrotAdapter(env)
            binding = adapter.binding(names)
            original_hash = model_hash(adapter.description.model)
            original_tolerance = env._backend._mjm.opt.tolerance
            tolerance = original_tolerance * scale
            predictor = (
                MJXModel(adapter, binding, binding)
                if dtype == "float32"
                else MJXModel(
                    adapter, binding, binding, MJXPredictionConfig(dtype, tolerance)
                )
            )
            assert env._backend._mjm.opt.tolerance == original_tolerance
            assert model_hash(adapter.description.model) == original_hash
            assert predictor.native_model.opt.tolerance == tolerance
            assert predictor.settings == {"dtype": dtype, "solver_tolerance": tolerance}
            for leaf in jax.tree.leaves((predictor.model, predictor.data)):
                if isinstance(leaf, jax.Array) and np.issubdtype(
                    leaf.dtype, np.floating
                ):
                    assert leaf.dtype == np.dtype(dtype)
            assert all(f.dtype == dtype for f in predictor.spec.output_fields)
            state = adapter.capture()
            context = jax.tree.map(lambda x: x[0], predictor.prepare(state))
            # Deliberately f64 optimizer input: no accidental promotion of physics.
            action = jax.numpy.zeros(12, dtype=jax.numpy.float64)
            prediction = jax.jit(predictor.predict)(context, action)
            assert jax.config.x64_enabled
            for name in ("qpos", "qvel", "policy_obs", "q_obs"):
                assert prediction[name].dtype == np.dtype(dtype)
                assert np.isfinite(np.asarray(prediction[name])).all()
            weights = jax.numpy.arange(1, 13, dtype=jax.numpy.float64)

            def score(a):
                return (predictor.predict(context, a)["qpos"][7:] * weights).sum()

            gradient = jax.jit(jax.jacfwd(score))(action)
            assert gradient.dtype == jax.numpy.float64
            direction = jax.numpy.linspace(-0.8, 1.0, 12)
            epsilon = 1e-3 if dtype == "float32" else 1e-5
            value = jax.jit(score)
            fd = (
                value(action + epsilon * direction)
                - value(action - epsilon * direction)
            ) / (2 * epsilon)
            assert np.isfinite(np.asarray(gradient)).all()
            np.testing.assert_allclose(
                np.asarray(gradient @ direction),
                np.asarray(fd),
                atol=2e-3 if dtype == "float32" else 1e-5,
                rtol=0.02,
            )
            torch.testing.assert_close(
                env._backend._qpos_t, state.native.integration["qpos"], atol=0, rtol=0
            )
    finally:
        env._backend.close()


def make_go2(count):
    import gym.envs  # noqa: F401
    from gym.utils.task_registry import task_registry

    cfg, train = task_registry.get_cfgs("go2trot")
    cfg, train = copy.deepcopy(cfg), copy.deepcopy(train)
    cfg.env.num_envs = count
    cfg.seed = 17
    task_registry.convert_frequencies_to_params(cfg, train)
    env = task_registry.make_env("go2trot", cfg, device="cuda:0", headless=True)
    env._resample_commands = lambda _: None
    env._push_robots = lambda: None
    return env, tuple(train.actor.obs)


@pytest.mark.warp
def test_warp_go2_branch_parity_and_borrowed_world_ownership():
    from learning.intervention.dynamics.warp import WarpRolloutModel
    from learning.intervention.helpers.observations import Go2TrotAdapter

    env, names = make_go2(1)
    prediction = None
    try:
        adapter = Go2TrotAdapter(env)
        binding = adapter.binding(names)
        rng = torch.cuda.get_rng_state()
        prediction = WarpRolloutModel(adapter, binding, binding, count=3)
        assert torch.equal(rng, torch.cuda.get_rng_state())
        snapshot = adapter.capture()
        assert snapshot.task["dof_pos_history"].shape == (1, 36)
        action = torch.linspace(-0.2, 0.2, 12, device="cuda").unsqueeze(0)
        prediction.begin(snapshot, 3)
        result = prediction.step(action.expand(3, -1))
        torch.testing.assert_close(
            env._backend._qpos_t, snapshot.native.integration["qpos"]
        )
        env.dof_pos_target.copy_(action * env.scales["dof_pos_target"])
        env.step()
        torch.testing.assert_close(
            result.policy_obs, env.get_states(names).expand(3, -1), atol=2e-5, rtol=2e-4
        )
        torch.testing.assert_close(
            prediction.env._backend._qpos_t,
            env._backend._qpos_t.expand(3, -1),
            atol=2e-6,
            rtol=2e-5,
        )
        torch.testing.assert_close(result.terminated, env.terminated.expand(3))
        prediction.begin(snapshot, 3)
        repeated = prediction.step(action.expand(3, -1))
        torch.testing.assert_close(
            result.policy_obs, repeated.policy_obs, atol=2e-5, rtol=2e-4
        )
        with pytest.raises(ValueError, match="unregistered"):
            adapter.binding(("invented_feature",))
    finally:
        if prediction is not None:
            prediction.close()
        env._backend.close()


@pytest.mark.warp
def test_mjx_go2_batch_parameters_history_and_forward_derivative():
    jax = pytest.importorskip("jax")
    import numpy as np
    from learning.intervention.dynamics.mjx import MJXModel, MJXPredictionConfig
    from learning.intervention.helpers.jax_artifacts import to_jax
    from learning.intervention.helpers.observations import Go2TrotAdapter

    env, names = make_go2(2)
    try:
        with jax.enable_x64(True):
            adapter = Go2TrotAdapter(env)
            binding = adapter.binding(names)
            predictor = MJXModel(
                adapter, binding, binding, MJXPredictionConfig("float64")
            )
            snapshot = adapter.capture()
            context = predictor.prepare(snapshot)
            action = torch.zeros(2, 12, device="cuda")
            predict = jax.jit(jax.vmap(predictor.predict))
            result = predict(context, to_jax(action, jax.numpy.float64))
            result["qpos"].block_until_ready()
            torch.testing.assert_close(
                env._backend._qpos_t, snapshot.native.integration["qpos"]
            )
            env.dof_pos_target.zero_()
            env.step()
            np.testing.assert_allclose(
                np.asarray(result["qpos"]),
                env._backend._qpos_t.cpu(),
                atol=5e-5,
                rtol=5e-5,
            )
            np.testing.assert_allclose(
                np.asarray(result["policy_obs"]),
                env.get_states(names).cpu(),
                atol=2e-3,
                rtol=2e-3,
            )
            single = jax.tree.map(lambda x: x[0], context)
            one = jax.jit(predictor.predict)(
                single, to_jax(action[0], jax.numpy.float64)
            )
            np.testing.assert_allclose(
                np.asarray(one["qpos"]), np.asarray(result["qpos"][0]), atol=1e-8
            )

            def score(a):
                return predictor.predict(single, a)["qpos"][2]

            a = to_jax(action[0], jax.numpy.float64)
            gradient = jax.jit(jax.jacfwd(score))(a)
            eps = 1e-5
            direction = jax.numpy.ones(12, dtype=jax.numpy.float64)
            fd = (
                jax.jit(score)(a + eps * direction)
                - jax.jit(score)(a - eps * direction)
            ) / (2 * eps)
            np.testing.assert_allclose(
                np.asarray(gradient.sum()), np.asarray(fd), atol=1e-5, rtol=1e-3
            )
            assert predictor.identity.transformations
            assert predictor.spec.capabilities.supports_batch
            # Distinct realized masses travel with each row, not the static base model.
            assert not torch.equal(
                snapshot.native.model_parameters["body_mass"][0],
                snapshot.native.model_parameters["body_mass"][1],
            )
            # Compiling conversion must not freeze gains or partial-reset state.
            env.p_gains[0].mul_(1.1)
            env._reset_idx(torch.tensor([False, True], device="cuda"))
            fresh = adapter.capture()
            prepared = predictor.prepare(fresh)
            for group, tensors in (
                ("integration", fresh.native.integration),
                ("parameters", fresh.native.model_parameters),
                ("task", fresh.task),
            ):
                for name, tensor in tensors.items():
                    np.testing.assert_array_equal(
                        np.asarray(prepared[group][name]), tensor.cpu().numpy()
                    )
    finally:
        env._backend.close()
