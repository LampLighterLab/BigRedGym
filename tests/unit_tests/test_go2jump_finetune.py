import ast
import copy
import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gym import GYM_ROOT_DIR
from gym.utils.helpers import class_to_dict
from gym.utils.original_cfg import (
    load_original_cfgs_from_run,
    original_cfg_source_dir,
)
from learning.modules.actor import Actor

from .go2jump_snapshot_fixtures import freeze_legacy_jump_manifest


@pytest.fixture(scope="module")
def launcher():
    path = (
        Path(GYM_ROOT_DIR)
        / "docs/plans/supplements/jump_controller/finetune_readiness.py"
    )
    spec = importlib.util.spec_from_file_location("jump_finetune_study", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def saved_parent(tmp_path):
    parent = tmp_path / "parent"
    shutil.copytree(
        Path(GYM_ROOT_DIR) / "gym/envs",
        parent / "files/gym/envs",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    freeze_legacy_jump_manifest(parent / "files/gym/envs", tmp_path)
    return parent


@pytest.fixture
def actor_optimizers():
    actor = Actor(3, 12, [4], normalize_obs=False)
    critic = torch.nn.Linear(3, 1)
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.00017)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=0.00017)
    for module, opt in ((actor, optimizer), (critic, critic_optimizer)):
        sum(parameter.square().sum() for parameter in module.parameters()).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        actor.std.copy_(torch.linspace(0.1, 0.4, 12))
    return actor, optimizer, critic, critic_optimizer


@pytest.mark.parametrize("branch", ["sigma_control", "sigma_reset"])
def test_sigma_intervention_isolated_and_learnable(launcher, actor_optimizers, branch):
    actor, optimizer, critic, critic_optimizer = actor_optimizers
    sigma = actor.std
    before_actor = copy.deepcopy(actor.state_dict())
    before_optimizer = copy.deepcopy(optimizer.state_dict())
    before_critic = copy.deepcopy(critic.state_dict())
    before_critic_optimizer = copy.deepcopy(critic_optimizer.state_dict())
    other_states = {
        parameter: state
        for parameter, state in optimizer.state.items()
        if parameter is not sigma
    }
    metadata = launcher.apply_sigma_intervention(actor, optimizer, branch)
    assert actor.std is sigma
    assert sigma.requires_grad and sigma.is_leaf
    assert sum(parameter is sigma for parameter in actor.parameters()) == 1
    assert metadata["sigma_before"] == before_actor["std"].tolist()
    assert metadata["sigma_after"] == sigma.detach().tolist()
    reset = branch == "sigma_reset"
    assert metadata["applied"] == reset
    assert metadata["optimizer_state_present_before"]
    assert metadata["optimizer_state_present_after"] == (not reset)
    assert metadata["cleared_state_entries"] == int(reset)
    assert metadata["cleared_state_keys"] == (
        ["exp_avg", "exp_avg_sq", "step"] if reset else []
    )
    assert metadata["cleared_state_step"] == (1.0 if reset else None)
    expected_actor = copy.deepcopy(before_actor)
    expected_optimizer = copy.deepcopy(before_optimizer)
    if reset:
        expected_actor["std"].fill_(0.05)
        del expected_optimizer["state"][metadata["optimizer_parameter_id"]]
    launcher._require_equal(actor.state_dict(), expected_actor, "actor")
    launcher._require_equal(optimizer.state_dict(), expected_optimizer, "optimizer")
    launcher._require_equal(critic.state_dict(), before_critic, "critic")
    launcher._require_equal(
        critic_optimizer.state_dict(), before_critic_optimizer, "critic_optimizer"
    )
    assert all(optimizer.state[p] is state for p, state in other_states.items())
    # Real Adam updates cross below .05: no freezing, floor, or repeated reset.
    for step in range(1, 3):
        previous_sigma = sigma.detach().clone()
        sigma.sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        assert torch.all(sigma < previous_sigma)
        assert optimizer.state[sigma]["step"].item() == step + int(not reset)
        if reset:
            assert torch.all(sigma < 0.05)


@pytest.mark.parametrize(
    "branch,factor",
    [
        ("control", 1.0),
        ("half", 0.5),
        ("linear", 1.0),
        ("sigma_control", 1.0),
        ("sigma_reset", 1.0),
    ],
)
def test_branch_changes_only_two_weights(launcher, saved_parent, branch, factor):
    parent_env, parent_train = load_original_cfgs_from_run("go2jump", saved_parent)
    env_cfg, train_cfg = launcher.build_branch_configs(saved_parent, branch)
    assert class_to_dict(env_cfg) == class_to_dict(parent_env)
    expected = class_to_dict(parent_train)
    expected["critic"]["reward"]["weights"]["jump_ready_progress"] *= factor
    expected["critic"]["reward"]["weights"]["jump_ready_completion"] *= factor
    assert class_to_dict(train_cfg) == expected


@pytest.mark.parametrize(
    "branch,launch_weight",
    [
        ("launch_control", 1.0),
        ("launch_x10", 10.0),
        ("launch_x100", 100.0),
        ("qualified_launch_control", 1.0),
        ("qualified_launch_x10", 10.0),
        ("rollout_control", 1.0),
        ("rollout_long", 1.0),
        ("concave_control", 1.0),
        ("concave_launch", 1.0),
    ],
)
def test_launch_branch_changes_only_launch_weight(
    launcher, saved_parent, branch, launch_weight
):
    parent_env, parent_train = load_original_cfgs_from_run("go2jump", saved_parent)
    env_cfg, train_cfg = launcher.build_branch_configs(saved_parent, branch)
    expected = class_to_dict(parent_train)
    expected["critic"]["reward"]["weights"]["jump_launch_velocity"] = launch_weight
    assert class_to_dict(env_cfg) == class_to_dict(parent_env)
    assert class_to_dict(train_cfg) == expected
    assert train_cfg.critic.reward.weights.jump_ready_progress == 1.0
    assert train_cfg.critic.reward.weights.jump_ready_completion == 5.0
    assert train_cfg.critic.reward.weights.jump_launch_delay == 1.1
    # Loading another branch must not reuse or mutate this branch's config tree.
    train_cfg.critic.reward.weights.jump_launch_velocity = -1.0
    _, fresh = launcher.build_branch_configs(saved_parent, branch)
    assert fresh.critic.reward.weights.jump_launch_velocity == launch_weight
    assert (
        class_to_dict(parent_train)["critic"]["reward"]["weights"][
            "jump_launch_velocity"
        ]
        == 1.0
    )


@pytest.mark.parametrize(
    "branch",
    [
        "launch_control",
        "launch_x10",
        "launch_x100",
        "delay_control",
        "delay_low",
        "exit_contact_velocity",
        "exit_velocity",
        "landing_control",
        "landing_valid_launch",
        "qualified_launch_control",
        "qualified_launch_x10",
    ],
)
@pytest.mark.parametrize("parent_weight", [0.0, 2.0, 10.0, None])
def test_launch_branch_rejects_invalid_parent_weight(
    launcher, saved_parent, branch, parent_weight
):
    source = original_cfg_source_dir(saved_parent) / "go2/go2jump_config.py"
    if parent_weight is None:
        # Corrupt only the historical parent's weight, not the modern subclass.
        text = source.read_text()
        body = ast.parse(text).body
        for name in ("Go2JumpRunnerCfg", "critic", "reward", "weights"):
            body = next(
                node
                for node in body
                if isinstance(node, ast.ClassDef) and node.name == name
            ).body
        assignment = next(
            node
            for node in body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "jump_launch_velocity"
                for target in node.targets
            )
        )
        lines = text.splitlines(keepends=True)
        del lines[assignment.lineno - 1 : assignment.end_lineno]
        source.write_text("".join(lines))
    else:
        launcher._rewrite_weights(source, {"jump_launch_velocity": parent_weight})
    with pytest.raises(ValueError, match="Parent launch weight must be"):
        launcher.build_branch_configs(saved_parent, branch)


@pytest.mark.parametrize(
    "branch,delay_weight",
    [
        ("delay_control", 1.1),
        ("delay_low", 0.1),
        ("exit_contact_velocity", 1.1),
        ("exit_velocity", 1.1),
        ("landing_control", 1.1),
        ("landing_valid_launch", 1.1),
    ],
)
def test_delay_branch_changes_only_delay_weight(
    launcher, saved_parent, branch, delay_weight
):
    parent_env, parent_train = load_original_cfgs_from_run("go2jump", saved_parent)
    env_cfg, train_cfg = launcher.build_branch_configs(saved_parent, branch)
    expected = class_to_dict(parent_train)
    expected["critic"]["reward"]["weights"]["jump_launch_delay"] = delay_weight
    assert class_to_dict(env_cfg) == class_to_dict(parent_env)
    assert class_to_dict(train_cfg) == expected
    assert train_cfg.critic.reward.weights.jump_ready_progress == 1.0
    assert train_cfg.critic.reward.weights.jump_ready_completion == 5.0
    assert train_cfg.critic.reward.weights.jump_launch_velocity == 1.0


@pytest.mark.parametrize(
    "branch",
    [
        "delay_control",
        "delay_low",
        "exit_contact_velocity",
        "exit_velocity",
        "landing_control",
        "landing_valid_launch",
        "qualified_launch_control",
        "qualified_launch_x10",
    ],
)
@pytest.mark.parametrize("parent_weight", [0.0, 0.1, 2.0, None])
def test_delay_branch_rejects_invalid_parent_weight(
    launcher, saved_parent, branch, parent_weight
):
    source = original_cfg_source_dir(saved_parent) / "go2/go2jump_config.py"
    if parent_weight is None:
        source.write_text(
            "\n".join(
                line
                for line in source.read_text().splitlines()
                if "jump_launch_delay =" not in line
            )
            + "\n"
        )
    else:
        launcher._rewrite_weights(source, {"jump_launch_delay": parent_weight})
    with pytest.raises(ValueError, match="Parent delay weight must be"):
        launcher.build_branch_configs(saved_parent, branch)


@pytest.mark.parametrize(
    "branch,factor",
    [
        ("control", 1.0),
        ("half", 0.5),
        ("linear", 1.0),
        ("sigma_control", 1.0),
        ("sigma_reset", 1.0),
        ("launch_control", 1.0),
        ("launch_x10", 1.0),
        ("launch_x100", 1.0),
        ("delay_control", 1.0),
        ("delay_low", 1.0),
        ("exit_contact_velocity", 1.0),
        ("exit_velocity", 1.0),
        ("landing_control", 1.0),
        ("landing_valid_launch", 1.0),
        ("qualified_launch_control", 1.0),
        ("qualified_launch_x10", 1.0),
        ("rollout_control", 1.0),
        ("rollout_long", 1.0),
        ("concave_control", 1.0),
        ("concave_launch", 1.0),
    ],
)
def test_saved_branch_roundtrips_without_mutating_parent(
    launcher, saved_parent, tmp_path, branch, factor
):
    source = original_cfg_source_dir(saved_parent) / "go2/go2jump_config.py"
    before = source.read_bytes()
    parent_hashes = launcher._source_hashes(original_cfg_source_dir(saved_parent))
    new_run = tmp_path / f"new_{branch}"
    launcher.save_branch_snapshot(new_run, saved_parent, branch)
    env_cfg, train_cfg = load_original_cfgs_from_run("go2jump", new_run)
    parent_env, parent_train = load_original_cfgs_from_run("go2jump", saved_parent)
    assert class_to_dict(env_cfg) == class_to_dict(parent_env)
    expected = class_to_dict(parent_train)
    expected["critic"]["reward"]["weights"]["jump_ready_progress"] *= factor
    expected["critic"]["reward"]["weights"]["jump_ready_completion"] *= factor
    if branch in ("launch_x10", "qualified_launch_x10"):
        expected["critic"]["reward"]["weights"]["jump_launch_velocity"] = 10.0
    elif branch == "launch_x100":
        expected["critic"]["reward"]["weights"]["jump_launch_velocity"] = 100.0
    elif branch == "delay_low":
        expected["critic"]["reward"]["weights"]["jump_launch_delay"] = 0.1
    assert class_to_dict(train_cfg) == expected
    assert source.read_bytes() == before
    assert (
        launcher._source_hashes(original_cfg_source_dir(saved_parent)) == parent_hashes
    )
    assert (
        original_cfg_source_dir(new_run)
        == (new_run / "files/original_cfg/gym/envs").resolve()
    )


def test_carried_parent_snapshot_is_used(launcher, saved_parent, tmp_path):
    old = original_cfg_source_dir(saved_parent)
    carried = saved_parent / "files/original_cfg/gym/envs"
    carried.parent.mkdir(parents=True)
    old.rename(carried)
    new_run = tmp_path / "from_carried"
    launcher.save_branch_snapshot(new_run, saved_parent, "half")
    _, train_cfg = load_original_cfgs_from_run("go2jump", new_run)
    assert train_cfg.critic.reward.weights.jump_ready_progress == 0.5
    assert train_cfg.critic.reward.weights.jump_ready_completion == 2.5


def test_runtime_expectation_includes_derived_push_interval(launcher, saved_parent):
    env_cfg, train_cfg = launcher.build_branch_configs(saved_parent, "half")
    args = SimpleNamespace(
        num_envs=2,
        updates=100,
        run_name="test",
        load_run="parent",
        device="cpu",
    )
    expected_env, expected_train = launcher._runtime_expectations(
        env_cfg, train_cfg, args
    )
    assert expected_env["push_interval"] == 250
    assert expected_train["runner"]["max_iterations"] == 100
    assert expected_train["critic"]["reward"]["weights"]["jump_ready_progress"] == 0.5


def test_restore_comparison_rejects_corrupted_tensor(launcher):
    saved = {"state": [torch.tensor([1.0, 2.0])]}
    launcher._require_equal({"state": [saved["state"][0].clone()]}, saved, "saved")
    with pytest.raises(RuntimeError, match="Tensor mismatch"):
        launcher._require_equal({"state": [torch.tensor([1.0, 3.0])]}, saved, "saved")


@pytest.mark.parametrize(
    "branch,form",
    [
        ("control", "quadratic"),
        ("half", "quadratic"),
        ("linear", "linear"),
        ("sigma_control", "quadratic"),
        ("sigma_reset", "quadratic"),
        ("launch_control", "quadratic"),
        ("launch_x10", "quadratic"),
        ("launch_x100", "quadratic"),
        ("delay_control", "quadratic"),
        ("delay_low", "quadratic"),
        ("exit_contact_velocity", "quadratic"),
        ("exit_velocity", "quadratic"),
        ("landing_control", "quadratic"),
        ("landing_valid_launch", "quadratic"),
        ("qualified_launch_control", "quadratic"),
        ("qualified_launch_x10", "quadratic"),
        ("concave_control", "quadratic"),
        ("concave_launch", "concave"),
    ],
)
def test_branch_runtime_shape_selection(launcher, branch, form):
    assert launcher.branch_launch_score_form(branch) == form


def test_branch_shape_rejects_unknown_branch(launcher):
    with pytest.raises(ValueError, match="Unknown readiness branch"):
        launcher.branch_launch_score_form("typo")
    with pytest.raises(ValueError, match="Unknown readiness branch"):
        launcher.branch_launch_exit_mode("typo")
    with pytest.raises(ValueError, match="Unknown readiness branch"):
        launcher.branch_landing_qualification("typo")


def test_landing_branches_differ_only_in_runtime_qualification(launcher, saved_parent):
    control = launcher.build_branch_configs(saved_parent, "landing_control")
    treatment = launcher.build_branch_configs(saved_parent, "landing_valid_launch")
    parent = load_original_cfgs_from_run("go2jump", saved_parent)
    for baseline, candidate, original in zip(control, treatment, parent, strict=True):
        assert class_to_dict(baseline) == class_to_dict(candidate)
        assert class_to_dict(candidate) == class_to_dict(original)
    assert launcher._weights("landing_control") == {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 1.0,
        "jump_launch_delay": 1.1,
    }
    for branch in launcher.WEIGHTS:
        assert launcher.branch_landing_qualification(branch) == (
            "valid_launch"
            if branch
            in (
                "landing_valid_launch",
                "qualified_launch_control",
                "qualified_launch_x10",
                "rollout_control",
                "rollout_long",
                "concave_control",
                "concave_launch",
            )
            else "legacy"
        )
    for branch in (
        "landing_control",
        "landing_valid_launch",
        "qualified_launch_control",
        "qualified_launch_x10",
    ):
        assert launcher.branch_launch_score_form(branch) == "quadratic"
        assert launcher.branch_launch_exit_mode(branch) == "contact_and_velocity"


@pytest.mark.parametrize("kind", ["missing", "duplicate"])
def test_snapshot_rejects_ambiguous_weight_source(
    launcher, saved_parent, tmp_path, kind
):
    source = original_cfg_source_dir(saved_parent) / "go2/go2jump_config.py"
    assignment = "                jump_ready_completion = 5.0"
    replacement = "" if kind == "missing" else f"{assignment}\n{assignment}"
    text = source.read_text()
    assert text.count(assignment) == 1
    source.write_text(text.replace(assignment, replacement))
    with pytest.raises(ValueError):
        launcher.save_branch_snapshot(tmp_path / "invalid", saved_parent, "half")


@pytest.mark.parametrize(
    "branch,corrupted_tree",
    [
        (branch, None)
        for branch in (
            "control",
            "half",
            "linear",
            "sigma_control",
            "sigma_reset",
            "launch_control",
            "launch_x10",
            "launch_x100",
            "delay_control",
            "delay_low",
            "exit_contact_velocity",
            "exit_velocity",
            "landing_control",
            "landing_valid_launch",
            "qualified_launch_control",
            "qualified_launch_x10",
            "rollout_control",
            "rollout_long",
            "concave_control",
            "concave_launch",
        )
    ]
    + [
        (branch, tree)
        for branch in (
            "sigma_control",
            "sigma_reset",
            "launch_control",
            "launch_x10",
            "launch_x100",
            "delay_control",
            "delay_low",
            "exit_contact_velocity",
            "exit_velocity",
            "landing_control",
            "landing_valid_launch",
            "qualified_launch_control",
            "qualified_launch_x10",
            "rollout_control",
            "rollout_long",
            "concave_control",
            "concave_launch",
        )
        for tree in (
            "actor_state_dict",
            "critic_state_dict",
            "optimizer_state_dict",
            "critic_optimizer_state_dict",
        )
    ],
)
@pytest.mark.parametrize("prepare_only", [True, False])
def test_launcher_persists_shape_and_audits_before_learning(
    launcher,
    saved_parent,
    tmp_path,
    monkeypatch,
    capsys,
    branch,
    prepare_only,
    actor_optimizers,
    corrupted_tree,
):
    """Synthetic restored runner exercises launcher wiring, not PPO or physics."""
    root = tmp_path / "product"
    parent = root / "logs/go2jump/parent"
    parent.parent.mkdir(parents=True)
    saved_parent.rename(parent)
    checkpoint = parent / "model_600.pt"
    actor, optimizer, critic, critic_optimizer = actor_optimizers
    saved = {
        "iter": 600,
        "actor_state_dict": copy.deepcopy(actor.state_dict()),
        "critic_state_dict": copy.deepcopy(critic.state_dict()),
        "optimizer_state_dict": copy.deepcopy(optimizer.state_dict()),
        "critic_optimizer_state_dict": copy.deepcopy(critic_optimizer.state_dict()),
    }
    torch.save(saved, checkpoint)
    checkpoint_before = checkpoint.read_bytes()
    monkeypatch.setattr(launcher, "ROOT", root)
    monkeypatch.setattr(launcher, "PARENT_SHA256", launcher._sha256(checkpoint))
    label_updates = 300 if branch in launcher.ROLLOUT_ENVS else 100
    run = parent.parent / f"Nov29_jump-finetune{label_updates}-{branch}-20261129-a"
    events = []
    interventions = []
    original_intervention = launcher.apply_sigma_intervention

    def intervene(actor, optimizer, branch):
        # The four trees must still exactly match the checkpoint at intervention.
        for key, state in (
            ("actor_state_dict", actor.state_dict()),
            ("optimizer_state_dict", optimizer.state_dict()),
            ("critic_state_dict", critic.state_dict()),
            ("critic_optimizer_state_dict", critic_optimizer.state_dict()),
        ):
            launcher._require_equal(state, saved[key], key)
        interventions.append(branch)
        return original_intervention(actor, optimizer, branch)

    monkeypatch.setattr(launcher, "apply_sigma_intervention", intervene)

    def namespace(tree):
        if isinstance(tree, dict):
            return SimpleNamespace(
                **{key: namespace(value) for key, value in tree.items()}
            )
        return tree

    def setup(args, env_cfg, train_cfg):
        expected_env, expected_train = launcher._runtime_expectations(
            env_cfg, train_cfg, args
        )
        expected_train["log_dir"] = str(run)
        expected_train["runner"]["replay"] = {}
        env = SimpleNamespace(
            cfg=namespace(expected_env),
            num_envs=args.num_envs,
            dt=expected_env["control"]["ctrl_dt"],
            launch_score_form="quadratic",
            launch_exit_mode="contact",
            landing_qualification="legacy",
            _backend=SimpleNamespace(close=lambda: events.append("close")),
        )

        def select(form):
            events.append(f"select:{form}")
            env.launch_score_form = form

        env.set_launch_score_form = select

        def select_exit(mode):
            events.append(f"exit:{mode}")
            env.launch_exit_mode = mode

        env.set_launch_exit_mode = select_exit

        def select_landing(mode):
            events.append(f"landing:{mode}")
            env.landing_qualification = mode

        env.set_landing_qualification = select_landing
        runner = SimpleNamespace(
            env=env,
            num_steps_per_env=max(
                1, expected_train["algorithm"]["rollout_size"] // args.num_envs
            ),
            actor_cfg=expected_train["actor"],
            critic_cfg=expected_train["critic"],
            alg_cfg=expected_train["algorithm"],
            it=600,
            num_learning_iterations=args.updates,
            alg=SimpleNamespace(
                actor=actor,
                critic=critic,
                optimizer=optimizer,
                critic_optimizer=critic_optimizer,
                learning_rate=0.001,
            ),
        )
        if corrupted_tree == "actor_state_dict":
            with torch.no_grad():
                actor.std.add_(0.1)
        elif corrupted_tree == "critic_state_dict":
            with torch.no_grad():
                critic.weight.add_(0.1)
        elif corrupted_tree == "optimizer_state_dict":
            optimizer.state[actor.std]["exp_avg"].add_(0.1)
        elif corrupted_tree == "critic_optimizer_state_dict":
            critic_optimizer.state[critic.weight]["exp_avg"].add_(0.1)
        return namespace(expected_train), runner

    def learn(train_cfg, runner):
        assert events == [
            f"select:{launcher.branch_launch_score_form(branch)}",
            f"exit:{launcher.branch_launch_exit_mode(branch)}",
            f"landing:{launcher.branch_landing_qualification(branch)}",
        ]
        metadata = json.loads((run / "branch_metadata.json").read_text())
        assert metadata["launch_score_form"] == runner.env.launch_score_form
        assert metadata["launch_exit_mode"] == runner.env.launch_exit_mode
        assert metadata["landing_qualification"] == runner.env.landing_qualification
        assert runner.alg.learning_rate == 0.00017
        events.append("learn")

    monkeypatch.setattr(launcher.train, "setup", setup)
    monkeypatch.setattr(launcher.train, "train", learn)
    args = [
        "--branch",
        branch,
        "--parent-run",
        "parent",
        "--device",
        "cpu",
        "--num_envs",
        str(launcher.ROLLOUT_ENVS[branch])
        if branch in launcher.ROLLOUT_ENVS and not prepare_only
        else "2",
    ]
    updates = (
        300
        if branch.startswith(("landing_", "qualified_launch_", "rollout_", "concave_"))
        else 100
    )
    args.extend(["--updates", str(updates)])
    if branch in launcher.ROLLOUT_ENVS and not prepare_only:
        # Real V17 invocations route to branch-specific counts/budgets by default.
        args = args[:6]
    if prepare_only:
        args.append("--prepare-only")
    if corrupted_tree:
        with pytest.raises(RuntimeError, match=f"Tensor mismatch at {corrupted_tree}"):
            launcher.main(args)
        assert interventions == []
        assert events == [
            f"select:{launcher.branch_launch_score_form(branch)}",
            f"exit:{launcher.branch_launch_exit_mode(branch)}",
            f"landing:{launcher.branch_landing_qualification(branch)}",
            "close",
        ]
        assert not (run / "branch_metadata.json").exists()
        assert checkpoint.read_bytes() == checkpoint_before
        return
    launcher.main(args)
    form = launcher.branch_launch_score_form(branch)
    metadata = json.loads((run / "branch_metadata.json").read_text())
    assert metadata["launch_score_form"] == form
    mode = {
        "exit_contact_velocity": "contact_and_velocity",
        "exit_velocity": "velocity",
        "landing_control": "contact_and_velocity",
        "landing_valid_launch": "contact_and_velocity",
        "qualified_launch_control": "contact_and_velocity",
        "qualified_launch_x10": "contact_and_velocity",
        "rollout_control": "contact_and_velocity",
        "rollout_long": "contact_and_velocity",
        "concave_control": "contact_and_velocity",
        "concave_launch": "contact_and_velocity",
    }.get(branch, "contact")
    assert metadata["launch_exit_mode"] == mode
    assert metadata["starting_iteration"] == 600
    landing = (
        "valid_launch"
        if branch
        in (
            "landing_valid_launch",
            "qualified_launch_control",
            "qualified_launch_x10",
            "rollout_control",
            "rollout_long",
            "concave_control",
            "concave_launch",
        )
        else "legacy"
    )
    assert metadata["landing_qualification"] == landing
    assert metadata["additional_updates"] == updates
    assert metadata["final_iteration"] == 600 + updates
    geometry = metadata["rollout_geometry"]
    count = metadata["env_cfg"]["env"]["num_envs"]
    assert geometry["num_envs"] == count
    assert geometry["policy_steps_per_env"] == 65536 // count
    assert geometry["control_dt_s"] == 0.02
    assert geometry["horizon_s"] == pytest.approx(65536 // count * 0.02)
    assert geometry["transitions_per_update"] == 65536
    assert geometry["total_transitions"] == 65536 * updates
    expected_weights = launcher._weights(branch)
    actual_weights = metadata["active_reward_config"]["weights"]
    assert all(
        actual_weights[name] == value for name, value in expected_weights.items()
    )
    assert metadata["active_reward_config"] == metadata["train_cfg"]["critic"]["reward"]
    assert all(metadata["validated_restoration"].values())
    if branch.startswith("sigma_"):
        assert interventions == [branch]
        assert metadata["sigma_intervention"]["applied"] == (branch == "sigma_reset")
        assert metadata["sigma_intervention"]["critic_unchanged"]
        assert metadata["sigma_intervention"]["critic_optimizer_unchanged"]
    else:
        assert interventions == []
        assert metadata["sigma_intervention"] is None
        for key, state in (
            ("actor_state_dict", actor.state_dict()),
            ("optimizer_state_dict", optimizer.state_dict()),
            ("critic_state_dict", critic.state_dict()),
            ("critic_optimizer_state_dict", critic_optimizer.state_dict()),
        ):
            launcher._require_equal(state, saved[key], key)
    assert metadata["learning_rate_alignment"]["aligned_scalar"] == 0.00017
    assert "launch_score_form" not in metadata["env_cfg"]
    assert "launch_score_form" not in metadata["train_cfg"]
    assert "launch_exit_mode" not in metadata["env_cfg"]
    assert "launch_exit_mode" not in metadata["train_cfg"]
    assert "landing_qualification" not in metadata["env_cfg"]
    assert "landing_qualification" not in metadata["train_cfg"]
    assert checkpoint.read_bytes() == checkpoint_before
    saved_env, saved_train = load_original_cfgs_from_run("go2jump", run)
    expected_env, expected_train = launcher.build_branch_configs(parent, branch)
    assert class_to_dict(saved_env) == class_to_dict(expected_env)
    assert class_to_dict(saved_train) == class_to_dict(expected_train)
    assert events == [
        f"select:{form}",
        f"exit:{mode}",
        f"landing:{landing}",
        *([] if prepare_only else ["learn"]),
        "close",
    ]
    output = capsys.readouterr().out
    assert f"LAUNCH_SCORE_FORM={form}" in output
    assert f"LAUNCH_EXIT_MODE={mode}" in output
    assert f"LANDING_QUALIFICATION={landing}" in output
    assert f"VERIFIED_WEIGHTS={json.dumps(expected_weights, sort_keys=True)}" in output


@pytest.mark.parametrize("branch", ["rollout_control", "rollout_long"])
def test_rollout_configs_match_qualified_control(launcher, saved_parent, branch):
    baseline = launcher.build_branch_configs(saved_parent, "qualified_launch_control")
    candidate = launcher.build_branch_configs(saved_parent, branch)
    assert [class_to_dict(cfg) for cfg in candidate] == [
        class_to_dict(cfg) for cfg in baseline
    ]
    assert launcher.branch_launch_score_form(branch) == "quadratic"
    assert launcher.branch_launch_exit_mode(branch) == "contact_and_velocity"
    assert launcher.branch_landing_qualification(branch) == "valid_launch"
    assert candidate[1].algorithm.rollout_size == 65536


@pytest.mark.parametrize(
    "branch", ["rollout_control", "rollout_long", "concave_control", "concave_launch"]
)
def test_rollout_rejects_nonproduct_parent_geometry(launcher, saved_parent, branch):
    source = original_cfg_source_dir(saved_parent) / "go2/go2trot_config.py"
    text = source.read_text()
    assert "rollout_size = 2**16" in text
    source.write_text(text.replace("rollout_size = 2**16", "rollout_size = 2**15"))
    with pytest.raises(ValueError, match="parent rollout_size=65536"):
        launcher.build_branch_configs(saved_parent, branch)


@pytest.mark.parametrize(
    "branch", ["rollout_control", "rollout_long", "concave_control", "concave_launch"]
)
@pytest.mark.parametrize("updates", [100, 299, 301, 600])
def test_rollout_budget_rejected_before_loading(launcher, branch, updates):
    with pytest.raises(SystemExit, match="2"):
        launcher.main(["--branch", branch, "--updates", str(updates)])


@pytest.mark.parametrize(
    "branch", ["rollout_control", "rollout_long", "concave_control", "concave_launch"]
)
@pytest.mark.parametrize("count", [2, 16, 1024])
def test_rollout_training_requires_approved_count(launcher, branch, count):
    with pytest.raises(SystemExit, match="2"):
        launcher.main(["--branch", branch, "--num_envs", str(count)])


@pytest.mark.parametrize(
    "count,steps,horizon", [(4096, 16, 0.32), (256, 256, 5.12), (2, 32768, 655.36)]
)
def test_geometry_uses_actual_worlds(launcher, count, steps, horizon):
    runner = SimpleNamespace(
        env=SimpleNamespace(num_envs=count, dt=0.02),
        num_steps_per_env=steps,
        alg_cfg={"rollout_size": 65536, "batch_size": 32768, "max_gradient_steps": 24},
    )
    geometry = launcher.rollout_geometry(runner, 300)
    assert geometry["policy_steps_per_env"] == steps
    assert geometry["horizon_s"] == pytest.approx(horizon)
    assert geometry["transitions_per_update"] == 65536
    assert geometry["total_transitions"] == 19660800
    runner.num_steps_per_env += 1
    with pytest.raises(RuntimeError, match="policy_steps_per_env"):
        launcher.rollout_geometry(runner, 300)


def test_concave_pair_changes_only_runtime_form(launcher, saved_parent):
    parent = load_original_cfgs_from_run("go2jump", saved_parent)
    configs = []
    for branch, form in (
        ("concave_control", "quadratic"),
        ("concave_launch", "concave"),
    ):
        candidate = launcher.build_branch_configs(saved_parent, branch)
        configs.append([class_to_dict(cfg) for cfg in candidate])
        assert configs[-1] == [class_to_dict(cfg) for cfg in parent]
        assert launcher.branch_launch_score_form(branch) == form
        assert launcher.branch_launch_exit_mode(branch) == "contact_and_velocity"
        assert launcher.branch_landing_qualification(branch) == "valid_launch"
        assert launcher.ROLLOUT_ENVS[branch] == 4096
        assert candidate[1].algorithm.rollout_size == 65536
    assert configs[0] == configs[1]
