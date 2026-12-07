"""The regular deployment command selects oscillator bundles without hardware."""

import json
import sys

import pytest
import torch

from go2_deploy import deploy
from go2_deploy.custom_implementation import oscillator_runtime as runtime


@pytest.mark.parametrize(
    "use_bundle, use_task", [(False, True), (True, False), (True, True)]
)
def test_normal_deploy_command_routes_to_oscillator(
    monkeypatch, tmp_path, use_bundle, use_task
):
    task = runtime.TASKS[0]
    argv = ["go2_deploy", "eth0"]
    if use_bundle:
        (tmp_path / "deploy_meta.json").write_text(json.dumps({"task_name": task}))
        argv += ["--bundle", str(tmp_path)]
    if use_task:
        argv += ["--task", task]
    calls = []
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        runtime,
        "deploy",
        lambda interface, bundle, *, task: calls.append((interface, bundle, task)),
    )

    deploy.main()

    assert calls == [("eth0", str(tmp_path) if use_bundle else None, task)]


def test_conflicting_task_is_rejected_and_stock_bundle_is_not_routed(tmp_path):
    meta = tmp_path / "deploy_meta.json"
    meta.write_text(json.dumps({"task_name": "go2trot"}))
    assert runtime.select_oscillator_task(bundle=tmp_path) is None
    meta.write_text(json.dumps({"task_name": runtime.TASKS[0]}))
    with pytest.raises(ValueError, match="Bundle is for"):
        runtime.select_oscillator_task("go2trot", tmp_path)


def test_task_only_loads_latest_checkpoint(monkeypatch, tmp_path):
    task = runtime.TASKS[0]
    cfg = runtime.oscillator_config(task)
    monkeypatch.setattr(runtime, "resolve_run_dir", lambda name: tmp_path)
    original = runtime.OscillatorActor(cfg.obs_dim())
    torch.save({"actor_state_dict": original.state_dict()}, tmp_path / "model_10.pt")
    torch.save({"actor_state_dict": original.state_dict()}, tmp_path / "model_2.pt")

    actor, loaded, source = runtime._deployment_policy(None, task)

    assert loaded.task_name == task
    assert source.endswith("/model_10.pt")
    torch.testing.assert_close(
        actor(torch.zeros(cfg.obs_dim())), original(torch.zeros(cfg.obs_dim()))
    )
