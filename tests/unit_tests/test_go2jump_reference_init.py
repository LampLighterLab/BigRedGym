from copy import deepcopy

import pytest
import torch

from gym.envs.go2.jump_reference import FIELDS
from gym.utils.task_registry import task_registry
from tests.unit_tests.conftest import vsim_guard


def make_env(task, n, device, backend="mujoco"):
    cfg, train = deepcopy(task_registry.get_cfgs(task))
    cfg.env.num_envs = n
    cfg.seed = 17
    task_registry.convert_frequencies_to_params(cfg, train)
    return task_registry.make_env(task, cfg, device, True, backend), train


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
            assert e.root_states[ids, 2].min() > 0.16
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
            assert torch.isfinite(e.contact_forces).all()
            assert not (
                e.contact_forces[ids][:, e._nonfoot_indices].norm(dim=-1) > 5
            ).any()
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
        counts = torch.ones(
            len(ids), len(e._results[0]), dtype=torch.bool, device=device
        )
        e._exclude_inherited_events(ids, counts)
        assert not counts[completed[ids], 2:5].any()
        previous = e._launch_best.clone()
        e.set_state("dof_pos_target", e.raw_dof_pos_target / e.scales["dof_pos_target"])
        e.step()
        assert not e._jump_measurements()[1][ids].any()
        assert (e.contact_forces[ids[16:20]][:, e.feet_indices, 2].abs() < 1e-3).all()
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


@pytest.mark.parametrize(
    "task, device, backend",
    [
        ("go2jump_persistent_reference", "cpu", "mujoco"),
        ("go2jump_standing_reference", "cpu", "mujoco"),
        pytest.param(
            "go2jump_persistent_reference", "cuda:0", "mujoco", marks=pytest.mark.warp
        ),
        pytest.param(
            "go2jump_standing_reference", "cuda:0", "mujoco", marks=pytest.mark.warp
        ),
        pytest.param(
            "go2jump_standing_reference", "cuda:0", "vsim", marks=pytest.mark.vsim
        ),
    ],
)
def test_persistent_reference_bank_and_schedule(device, task, backend):
    if backend == "vsim":
        vsim_guard()
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from start_from_scratch_train import training_plan

    assert training_plan(experiment="R3").total_updates == 2000
    assert training_plan(experiment="R3", iterations=4000).total_updates == 4000
    assert training_plan(experiment="R2").total_updates == 1000
    e, tr = make_env(task, 64, device, backend)
    try:
        update = 1
        if backend == "vsim":
            # Exercise real force sensor output prior to an airborne reset.
            for _ in range(12):
                e.step()
        e.enable_reference_initialization(lambda: update)
        mask = torch.arange(64, device=device) < 56
        select = e._select_starts

        def force(mask):
            select(mask)
            ids = mask.nonzero().flatten()
            rows = torch.arange(ids.numel(), device=device)
            e._assisted_ids, e._rows = ids, rows
            e.category[ids] = (1 + rows // 4).clamp(max=5)
            e._air[ids] = rows >= 16

        if backend == "vsim":
            # At least one target slot must still have a loaded foot sensor.
            assert e.contact_forces[16:56][:, e.feet_indices, 2].abs().max() > 1
        e._select_starts = force
        others = e.root_states[~mask].clone()
        other_dofs = e.dof_pos[~mask].clone()
        other_velocities = e.dof_vel[~mask].clone()
        other_contacts = e.contact_forces[~mask].clone()
        e.to_be_reset[mask] = True
        e._reset_idx(mask)
        assert torch.equal(e.root_states[~mask], others) and e.to_be_reset[mask].all()
        for live, before in (
            (e.dof_pos, other_dofs),
            (e.dof_vel, other_velocities),
            (e.contact_forces, other_contacts),
        ):
            torch.testing.assert_close(live[~mask], before, rtol=0, atol=1e-5)
        for name in ("root_states", "dof_pos", "dof_vel"):
            expected = e.references[name].clone()
            if name == "root_states":
                expected[:, :3] += e.env_origins[mask]
            torch.testing.assert_close(
                getattr(e, name)[mask], expected, atol=2e-5, rtol=0
            )
        torch.testing.assert_close(
            e.root_states[16:56, 2],
            e.root_states.new_tensor(e.heights).repeat_interleave(8),
        )
        assert not e.touchdown[16:56].any() and e.apex_recorded[16:56].all()
        assert not e.launch_complete[16:56].any() and e._inherited[16:56, :2].all()
        assert (e.dof_pos[16:56] >= e.dof_pos_limits[:, 0] - 1e-6).all()
        assert (e.dof_pos[16:56] <= e.dof_pos_limits[:, 1] + 1e-6).all()
        assert all(
            torch.isfinite(e.get_states(net.obs)).all() for net in (tr.actor, tr.critic)
        )
        if device == "cpu":
            for data in e._backend._datas[16:56]:
                assert not (data.contact.dist < 0).any()
        for name in (
            "dof_pos_target",
            "raw_dof_pos_target",
            "_previous_action",
            "dof_pos_history",
            "phase",
        ):
            torch.testing.assert_close(getattr(e, name)[:56], e.references[name])
        e.step()
        assert torch.isfinite(e.contact_forces).all()
        # The lowest (0.22 m) references can land during this control step.
        # Higher references must have fresh, unloaded force readings.
        assert not e.contact_forces[24:56].abs().gt(0.001).any()
        for value in (
            e._apex_pulse,
            e._landing_pulse,
            e._ready_progress_pulse,
            e._ready_completion_pulse,
            e._integrals["launch_velocity"],
            e._integrals["launch_delay"],
        ):
            assert not value[16:56].any()
        # Inspect each absolute transition with sampled rows and actual frequencies.
        e._select_starts = select
        for update, stage in [
            (1, 0),
            (400, 0),
            (401, 1),
            (1000, 1),
            (1001, 2),
            (4000, 2),
        ]:
            before = e._starts.clone()
            for _ in range(80):
                select(mask)
            proportions = (e._starts - before).float() / (80 * 56)
            torch.testing.assert_close(
                proportions,
                e.root_states.new_tensor(e.probabilities[stage]),
                rtol=0,
                atol=0.035,
            )
        # A sustained hold followed by a second flight exercises both bounds.
        e._air[:] = True
        e.active[:] = True
        e.touchdown[:] = True
        e._forbidden_step[:] = False
        e.flight_confirmed[:] = True
        e._touchdown_stability_best[:] = 1
        e._touchdown_stability_pulse.zero_()
        stable = torch.ones_like(e.ready)
        for _ in range(250):
            e._update_touchdown_stability_reward(0.005, stable, stable)
        torch.testing.assert_close(
            e._touchdown_stability_pulse, torch.full_like(e.peak_height, 0.30)
        )
        for _ in range(8):
            e._update_launch_complete(stable)
        torch.testing.assert_close(
            e._touchdown_stability_pulse, torch.full_like(e.peak_height, 0.10)
        )
        assert not e.launch_complete.any()
    finally:
        e._backend.close()


@pytest.mark.parametrize(
    "device, backend",
    [
        ("cpu", "mujoco"),
        pytest.param("cuda:0", "mujoco", marks=pytest.mark.warp),
        pytest.param("cuda:0", "vsim", marks=pytest.mark.vsim),
    ],
)
def test_reference_reset_uses_only_shared_interface(monkeypatch, device, backend):
    if backend == "vsim":
        vsim_guard()
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    e, tr = make_env("go2jump_standing_reference", 64, device, backend)
    try:
        steps = 0
        step = e._backend.step
        measurements = e._jump_measurements

        def tracked_step(torques):
            nonlocal steps
            step(torques)
            steps += 1

        def checked_measurements():
            assert steps > 0, "Contacts must not be consumed before physics steps"
            return measurements()

        def forbidden_refresh(_):
            pytest.fail("Reference restoration requested a backend-specific refresh")

        monkeypatch.setattr(e._backend, "step", tracked_step)
        monkeypatch.setattr(e, "_jump_measurements", checked_measurements)
        monkeypatch.setattr(
            e._backend, "refresh_reset_contact_forces", forbidden_refresh, raising=False
        )
        e.enable_reference_initialization(lambda: 1)
        e._reset_idx(torch.ones(64, dtype=torch.bool, device=device))
        assert steps == 0, "Reference restoration must not advance any world"
        assert e._assisted_ids.numel()
        observations = [e.get_states(net.obs).clone() for net in (tr.actor, tr.critic)]
        torques = e._compute_torques().clone()
        # Model arbitrarily stale reset-time contacts. Neither the next action's
        # inputs nor the first torque computation may depend on these values.
        e.contact_forces.fill_(1e6)
        for net, before in zip((tr.actor, tr.critic), observations):
            torch.testing.assert_close(e.get_states(net.obs), before, rtol=0, atol=0)
        torch.testing.assert_close(e._compute_torques(), torques, rtol=0, atol=0)
        e.step()
        assert steps == e.cfg.control.decimation
        assert torch.isfinite(e.contact_forces).all()
        assert e.contact_forces.abs().max() < 1e6
    finally:
        e._backend.close()


def test_supported_reference_bank_penetration_cpu():
    # Native geometry validation belongs in a MuJoCo-specific test, not in the
    # task's shared-interface reference generator.
    e, _ = make_env("go2jump_reference_init", 18, "cpu")
    try:
        e.enable_reference_initialization(lambda: 1)
        for name in ("root_states", "dof_pos", "dof_vel"):
            value = e.references[name].clone()
            if name == "root_states":
                value[:, :3] += e.env_origins
            getattr(e, name).copy_(value)
        e._backend.reset_state(torch.ones(18, dtype=torch.bool))
        for data in e._backend._datas:
            assert min((c.dist for c in data.contact), default=0.0) >= -0.004
    finally:
        e._backend.close()


def test_soft_wait_schedule_horizon_and_readiness():
    e, tr = make_env("go2jump_standing_reference", 48, "cpu")
    try:
        assert e.cfg.control.stiffness == dict.fromkeys(("hip", "thigh", "calf"), 30.0)
        assert (
            e.cfg.control.action_ema_enabled and e.cfg.control.action_ema_tau == 0.095
        )
        assert e.dt == 0.01 and e.cfg.control.decimation == 2
        assert e.p_gains.min() >= 27 and e.p_gains.max() <= 33
        assert e.d_gains.min() >= 1.6 and e.d_gains.max() <= 2.4
        e.set_scheduled_training_trigger("ready_or_terminate")
        e.enable_reference_initialization(lambda: 1)
        ids = torch.arange(e.num_envs)
        all_rows = torch.ones_like(e.ready)
        e._select_starts = lambda mask: None
        e.category.zero_()
        e._assisted_ids = e._rows = ids[:0]
        never = 0
        for _ in range(40):
            e._reset_idx(all_rows)
            assert (e.no_trigger == e._auto_consumed).all()
            never += int(e.no_trigger.sum())
            delay = e.cfg.jump.auto_trigger_delay + e._auto_wait
            assert delay.min() >= 0.3 and delay.max() <= 3.0
        assert 0.21 < never / (40 * 48) < 0.29
        no = e.no_trigger.clone()
        e._software_age.fill_(3.1)
        e._readiness_elapsed.fill_(3.1)
        e.ready[:] = ids % 2 == 0
        ready = e.ready.clone()
        e._post_decimation_step()
        assert (e.time_since_trigger[no] == -1).all() and not e._actor_triggered[
            no
        ].any()
        assert e._actor_triggered[~no & ready].all()
        assert (e.outcome[~no & ~ready] == 4).all()
        # Pending ordinary episodes with a missed readiness deadline still
        # time out at tick 700. A physical stop has priority at the horizon.
        e._update_jump_state()
        assert (e.outcome[no] == 0).all()
        e.episode_length_buf.fill_(699)
        e._check_terminations_and_timeouts()
        assert not e.to_be_reset[no].any()
        e.outcome[ids[no][0]] = 2
        e.episode_length_buf.add_(1)
        e._check_terminations_and_timeouts()
        assert e.terminated[ids[no][0]] and e.timed_out[ids[no][1:]].all()
        assert (e.get_states(tr.actor.obs)[no, 6] == -1).all()
    finally:
        e._backend.close()


@pytest.mark.parametrize(
    "options, backend, worlds, updates, interval",
    [
        ([], "mujoco", 2048, 1000, 100),
        (["--backend", "vsim"], "vsim", 2048, 1000, 100),
        (["--backend", "vsim", "--smoke", "cuda:0"], "vsim", 32, 10, 5),
    ],
)
def test_submission_command_selects_trained_standing_recipe(
    monkeypatch, options, backend, worlds, updates, interval
):
    import sys
    from unittest.mock import Mock
    import start_from_scratch_train as launcher

    execute = Mock()
    monkeypatch.setattr(sys, "argv", ["start_from_scratch_train.py", *options])
    monkeypatch.setattr(launcher.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(launcher, "train_from_scratch", execute)
    launcher.main()
    execute.assert_called_once_with(
        launcher.TrainingPlan("cuda:0", worlds, updates, interval, 17),
        smoke="--smoke" in options,
        experiment="V05",
        backend=backend,
    )


def test_vsim_rejects_cpu_smoke(monkeypatch, capsys):
    import sys
    import start_from_scratch_train as launcher

    monkeypatch.setattr(
        sys, "argv", ["start_from_scratch_train.py", "--backend", "vsim", "--smoke"]
    )
    with pytest.raises(SystemExit) as exc:
        launcher.main()
    assert exc.value.code == 2
    assert "VSim requires a CUDA device" in capsys.readouterr().err


def test_launcher_passes_same_recipe_to_both_backends(monkeypatch):
    from gym.utils.helpers import class_to_dict
    from start_from_scratch_train import train, train_from_scratch, training_plan

    class StopBeforeBackendSetup(Exception):
        pass

    requests = []

    def setup(args, env_cfg, runner_cfg):
        options = vars(args).copy()
        backend = options.pop("backend")
        options.pop("run_name")
        requests.append(
            (backend, options, class_to_dict(env_cfg), class_to_dict(runner_cfg))
        )
        raise StopBeforeBackendSetup

    monkeypatch.setattr(train, "setup", setup)
    plan = training_plan(experiment="V05")
    for backend in ("mujoco", "vsim"):
        with pytest.raises(StopBeforeBackendSetup):
            train_from_scratch(plan, smoke=False, experiment="V05", backend=backend)
    assert [request[0] for request in requests] == ["mujoco", "vsim"]
    assert requests[0][1:] == requests[1][1:]
    assert requests[0][1]["task"] == "go2jump_standing_reference"


def test_vsim_masked_commit_reads_contacts_without_advancing_physics():
    from unittest.mock import Mock, call

    from gym.envs.base.vsim_backend import VSimBackend

    backend = VSimBackend()
    backend._mask = torch.zeros(2, dtype=torch.bool)
    backend._has_free_joint = True
    backend._native_to_canonical_dof = torch.tensor([1, 0])
    backend._dof_pos_view = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    backend._dof_vel_view = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    backend._jp_set = torch.empty(2, 2)
    backend._jv_set = torch.empty(2, 2)
    backend._root_states_t = torch.zeros(2, 13)
    backend._root_states_t[:, 2] = torch.tensor([0.6, 0.3])
    backend._root_states_t[:, 6] = 1
    backend._root_tf_set = torch.zeros(2, 1, 7)
    backend._root_vel_set = torch.zeros(2, 1, 6)
    backend._aks_set_arr = object()
    backend._aks_get_arr = object()
    backend._lt_arr = object()
    backend._lv_arr = object()
    backend._fs_arr = torch.empty(2)
    backend._gym = Mock()
    backend._sync_assembled_states = Mock()
    native_heights = torch.tensor([0.3, 0.3])
    native_joint_pos = torch.zeros(2, 2)

    def commit(_):
        mask = backend._mask
        native_heights[mask] = backend._root_tf_set[mask, 0, 6]
        native_joint_pos[mask] = backend._jp_set[mask]

    def read_forces(out):
        # This mock checks SDK call ordering only, not native force freshness.
        out.copy_(torch.where(native_heights < 0.4, 10.0, 0.0))

    backend._gym.set_articulation_kinematic_states.side_effect = commit
    backend._gym.get_sensor_forces.side_effect = read_forces
    backend.reset_state(torch.tensor([True, False]))

    assert backend._gym.mock_calls == [
        call.set_articulation_kinematic_states(backend._aks_set_arr),
        call.compute_kinematics(),
        call.get_articulation_kinematic_states(backend._aks_get_arr),
        call.get_link_transforms(backend._lt_arr),
        call.get_link_velocities(backend._lv_arr),
        call.get_sensor_forces(backend._fs_arr),
    ]
    backend._sync_assembled_states.assert_called_once_with()
    torch.testing.assert_close(native_heights, torch.tensor([0.6, 0.3]))
    torch.testing.assert_close(native_joint_pos, torch.tensor([[2.0, 1.0], [0.0, 0.0]]))
    torch.testing.assert_close(backend._fs_arr, torch.tensor([0.0, 10.0]))
