"""Runner integration with synthetic artifacts: reproducibility, outputs and reset."""

import copy
import json

import pytest
import torch

from gym.utils.task_registry import task_registry
from learning.algorithms.fqe import QNetwork
from learning.intervention.helpers.artifacts import TorchQArtifact, file_hash
from learning.intervention.helpers.observations import Go2TrotAdapter
from learning.modules.actor import Actor
from learning.offline.contracts import (
    HEIGHT_Q_FORMAT,
    RETURN_CONVENTION,
    SCHEMA_VERSION,
)
from scripts.test_intervention import parser, run


def make_artifacts(path):
    cfg, train = task_registry.get_cfgs("go2trot")
    cfg, train = copy.deepcopy(cfg), copy.deepcopy(train)
    cfg.env.num_envs, cfg.seed = 2, 19
    task_registry.convert_frequencies_to_params(cfg, train)
    env = task_registry.make_env("go2trot", cfg, device="cpu", headless=True)
    try:
        binding = Go2TrotAdapter(env).binding(train.actor.obs)
    finally:
        env._backend.close()
    width = binding.observation_spec.size
    actor_cfg = dict(
        hidden_dims=[8],
        activation="elu",
        init_noise_std=0.1,
        normalize_obs=False,
        smooth_exploration=False,
    )
    actor = Actor(width, 12, **actor_cfg)
    policy_path = path / "policy.pt"
    torch.save({"actor_state_dict": actor.state_dict()}, policy_path)
    spec = dict(
        obs_names=list(binding.obs_names),
        obs_dims=list(binding.obs_dims),
        action_names=list(binding.action_names),
        action_dim=12,
        action_convention=binding.action_convention,
        scales=binding.scales,
        control_dt=binding.control_dt,
        checkpoint_sha256=file_hash(policy_path),
        actor_cfg=actor_cfg,
        n_policy_steps=1,
    )
    qdir = path / "q"
    qdir.mkdir()
    torch.save(QNetwork(width, 12, (8,), "elu").state_dict(), qdir / "q.pt")
    manifest = dict(
        format=HEIGHT_Q_FORMAT,
        schema_version=SCHEMA_VERSION,
        obs_dim=width,
        action_dim=12,
        hidden_dims=[8],
        activation="elu",
        obs_mean=[0.0] * width,
        obs_std=[1.0] * width,
        gamma=0.9,
        failure_value=-10.0,
        return_convention=RETURN_CONVENTION,
        policy_spec=spec,
    )
    (qdir / "manifest.json").write_text(json.dumps(manifest))
    return policy_path, qdir


@pytest.mark.parametrize(
    "method", ["plain", "max_Q", "nearest_feasible", "sequential_rejection"]
)
def test_runner_repeats_and_records_pre_reset_outcomes(tmp_path, monkeypatch, method):
    policy, q = make_artifacts(tmp_path)
    make_env = task_registry.make_env

    def short_episode(*args, **kwargs):
        env = make_env(*args, **kwargs)
        env.max_episode_length = 1
        return env

    monkeypatch.setattr(task_registry, "make_env", short_episode)
    trials = []
    for trial in ("first", "repeat"):
        directory = tmp_path / trial
        args = parser().parse_args(
            [
                "--method",
                method,
                "--policy",
                str(policy),
                "--q-artifact",
                str(q),
                "--threshold=-5",
                "--device",
                "cpu",
                "--batch-size",
                "2",
                "--steps",
                "3",
                "--output",
                str(directory),
            ]
        )
        summary = run(args)
        assert summary["numerical_failures"] == 0
        records = [
            json.loads(line)
            for line in (directory / "steps.jsonl").read_text().splitlines()
        ]
        assert all(all(record["timed_out"]) for record in records)
        assert all(len(record["action"]) == 2 for record in records)
        assert all("actual_forward_residual" in record for record in records)
        trials.append(records)
    assert [r["action"] for r in trials[0]] == [r["action"] for r in trials[1]]


def test_runner_rejects_batched_mppi_and_batch_latency_gate(tmp_path):
    args = parser().parse_args(
        [
            "--method",
            "mppi",
            "--policy",
            "unused.pt",
            "--batch-size",
            "2",
            "--output",
            str(tmp_path),
        ]
    )
    with pytest.raises(ValueError, match="B=1"):
        run(args)
    args.method, args.require_latency_ms = "plain", 50.0
    with pytest.raises(ValueError, match="batch evaluation"):
        run(args)


@pytest.mark.parametrize("handling", ["stop", "nominal"])
def test_runner_records_numerical_failure(tmp_path, monkeypatch, handling):
    policy, q = make_artifacts(tmp_path)

    def invalid_q(self, obs, actions):
        return torch.full_like(actions[:, 0], torch.nan)

    monkeypatch.setattr(TorchQArtifact, "predict", invalid_q)
    directory = tmp_path / "failed"
    args = parser().parse_args(
        [
            "--method",
            "max_Q",
            "--policy",
            str(policy),
            "--q-artifact",
            str(q),
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--steps",
            "1",
            "--on-numerical-failure",
            handling,
            "--output",
            str(directory),
        ]
    )
    if handling == "stop":
        with pytest.raises(RuntimeError, match="evaluator was not stepped"):
            run(args)
        failure = json.loads((directory / "failure.json").read_text())
        assert failure["failed_environment_ids"] == [0, 1]
        assert failure["evaluator_stepped"] is False
        assert not (directory / "steps.jsonl").read_text()
    else:
        summary = run(args)
        assert summary["numerical_failures"] == 2
        text = (directory / "steps.jsonl").read_text()
        assert "NaN" not in text and "Infinity" not in text
        record = json.loads(text)
        assert record["diagnostics"]["finite"] == [False, False]
        assert record["current_q"] == [None, None]
