from copy import deepcopy

import pytest
import torch

from gym.envs.go2.jump_reference import FIELDS
from gym.utils.task_registry import task_registry


def make_env(task, n, device):
    cfg, train = deepcopy(task_registry.get_cfgs(task))
    cfg.env.num_envs = n
    cfg.seed = 17
    task_registry.convert_frequencies_to_params(cfg, train)
    return task_registry.make_env(task, cfg, device, True, "mujoco"), train


def test_reference_task_is_ordinary_by_default():
    baseline, _ = make_env("go2jump_sim_reference", 3, "cpu")
    study, _ = make_env("go2jump_reference_init", 3, "cpu")
    try:
        assert study.references is None
        for _ in range(4):
            for env in (baseline, study):
                env.set_state("dof_pos_target", torch.full((3, 12), 0.1))
                env.step()
            for key in FIELDS:
                assert torch.equal(getattr(study, key), getattr(baseline, key)), key
    finally:
        baseline._backend.close()
        study._backend.close()


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.warp)]
)
def test_reference_restoration(device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    e, train = make_env("go2jump_reference_init", 48, device)
    try:
        e.set_scheduled_training_trigger("ready_or_terminate")
        it = 1
        e.enable_reference_initialization(lambda: it)
        assert e.category.unique().tolist() == [0, 1, 2, 3]
        all_ids = torch.arange(48, device=device)
        before = e._starts.clone()
        mask = all_ids % 2 == 0
        for it in (400, 401, 800, 801):
            e.step()
            saved = {k: getattr(e, k)[~mask].clone() for k in FIELDS}
            flags = (e.terminated, e.timed_out, e.to_be_reset)
            for flag in flags:
                flag[mask] = True
            e._reset_idx(mask)
            for flag in flags:
                assert flag[mask].all()
            for k, v in saved.items():
                torch.testing.assert_close(getattr(e, k)[~mask], v, rtol=0, atol=0)
            ids, rows = e._assisted_ids, e._rows
            if it == 801:
                assert not ids.numel()
                assert (e.category[mask] == 0).all()
                break
            assert ids.numel()
            for k in FIELDS:
                v = e.references[k][rows].clone()
                if k == "root_states":
                    v[:, :3] += e.env_origins[ids]
                if k == "_trigger_xy":
                    v += e.env_origins[ids, :2]
                torch.testing.assert_close(getattr(e, k)[ids], v)
            for k in (
                "_ready_progress_pulse",
                "_ready_completion_pulse",
                "_apex_pulse",
                "_landing_pulse",
                "_touchdown_stability_pulse",
                "touchdown",
                "apex_recorded",
                "flight_confirmed",
                "_recovery_complete",
            ):
                assert not getattr(e, k)[ids].any()
            assert not e._integrals["launch_velocity"][ids].any()
            ratio = (
                e.root_states[ids, 9]
                / (2 * 9.81 * (e.goal_height[ids, 0] - e.root_states[ids, 2])).sqrt()
            ).clamp(0, 1)
            assert (e._launch_best[ids] + 1e-6 >= ratio).all()
            assert e._auto_consumed[ids].all() and e._actor_triggered[ids].all()
            ordinary = mask & (e.category == 0)
            assert (
                not e._auto_consumed[ordinary].any()
                and (e.time_since_trigger[ordinary] == -1).all()
            )
            assert not (
                e.contact_forces[ids][:, e._nonfoot_indices].norm(dim=-1) > 5
            ).any()
            assert e.root_states[ids, 2].min() > 0.16
            # A foot can unload under changed mass, gains or prior torque. Check
            # actual upward support as well as collision geometry at the reset.
            assert (e.contact_forces[ids][:, e.feet_indices, 2].sum(1) > 5).all()
            for net, dim in [(train.actor, 47), (train.critic, 51)]:
                obs = e.get_states(net.obs)
                assert obs.shape == (48, dim) and torch.isfinite(obs).all()
            torch.testing.assert_close(
                e.phase_obs[ids], torch.cat((e.phase[ids].sin(), e.phase[ids].cos()), 1)
            )
            applied = e.dof_pos_target.clone()
            raw = torch.full_like(applied, 0.1)
            accepted = e.metric_accepted_triggers.clone()
            e.set_state("dof_pos_target", raw)
            e.step()
            torch.testing.assert_close(
                e.dof_pos_target,
                applied.lerp(raw * e.scales["dof_pos_target"], e.action_ema_alpha),
            )
            assert e.metric_accepted_triggers == accepted
            assert not e.terminated[ids].any()
        assert (e._starts - before).sum() == 4 * mask.sum()
        e.disable_reference_initialization()
        e.reset()
        assert (e.time_since_trigger == -1).all() and not e.active.any()
    finally:
        e._backend.close()


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.warp)]
)
def test_complete_reference_resets(device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    e, tr = make_env("go2jump_complete_reference", 48, device)
    try:
        assert e.references is None
        stage = 1
        e.enable_reference_initialization(lambda: stage)
        mask = torch.arange(48, device=device) % 2 == 1
        # Force all 24 bank rows through the real masked reset, retaining the
        # naturally randomized per-world model and leaving the other 24 live.
        sample = e._select_starts

        def every_row(mask):
            sample(mask)
            ids = mask.nonzero().flatten()
            rows = torch.arange(len(ids), device=device)
            e._assisted_ids, e._rows = ids, rows
            e.category[ids] = 1 + rows // e.rows_per_category

        e._select_starts = every_row
        snapshot = {k: getattr(e, k)[~mask].clone() for k in e.fields}
        other_forces = e.contact_forces[~mask].clone()
        e.to_be_reset[mask] = True
        e._reset_idx(mask)
        for k in e.fields:
            torch.testing.assert_close(
                getattr(e, k)[~mask], snapshot[k], rtol=0, atol=0
            )
            ref = e.references[k].clone()
            if k == "root_states":
                ref[:, :3] += e.env_origins[mask]
            elif k == "_trigger_xy":
                ref += e.env_origins[mask, :2]
            torch.testing.assert_close(getattr(e, k)[mask], ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            e.contact_forces[~mask], other_forces, rtol=0, atol=0
        )
        assert e.to_be_reset[mask].all()
        assert all(
            torch.isfinite(e.get_states(net.obs)).all() for net in (tr.actor, tr.critic)
        )
        assert e.get_states(tr.actor.obs).shape == (48, 47)
        for k in (
            "_apex_pulse",
            "_landing_pulse",
            "_ready_progress_pulse",
            "_ready_completion_pulse",
            "_touchdown_stability_pulse",
        ):
            assert not getattr(e, k)[mask].any()
        assert not any(v[mask].any() for v in e._integrals.values())
        ids = e._assisted_ids
        completed = e.apex_recorded.clone()
        assert completed[ids[-6:]].all() and e.touchdown[ids[-4:]].all()
        assert not e.touchdown[ids[16:20]].any()
        assert not e._jump_measurements()[1][ids].any()
        assert (e.contact_forces[ids[16:20]][:, e.feet_indices, 2].abs() < 1e-3).all()
        counts = torch.ones(
            len(ids), len(e._results[0]), dtype=torch.bool, device=device
        )
        e._exclude_inherited_events(ids, counts)
        assert not counts[completed[ids], 2:5].any()
        previous = e._launch_best.clone()
        e.set_state("dof_pos_target", e.raw_dof_pos_target / e.scales["dof_pos_target"])
        e.step()
        torch.testing.assert_close(
            e._integrals["launch_velocity"][mask],
            ((2 - e._launch_best) * e._launch_best - (2 - previous) * previous)[mask],
            atol=1e-6,
            rtol=1e-5,
        )
        assert not e._apex_pulse[completed].any()
        assert not e._ready_completion_pulse[mask].any()
        e._select_starts = sample
        for stage in (400, 401, 700, 701):
            e._reset_idx(mask)
            assert (e.category[mask] != 0).any().item() == (stage <= 700)
        e.disable_reference_initialization()
        e.reset()
        assert (e.time_since_trigger == -1).all()
    finally:
        e._backend.close()
