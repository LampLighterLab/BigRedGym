"""Export the oscillator checkpoint without importing branch training code."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from go2_deploy.deploy_config import DeployConfig
from go2_deploy.policy_bundle import (
    META_FILE,
    POLICY_FILE,
    _scaling_snapshot,
    _sha256,
    load_bundle,
)
from go2_deploy.utility.import_custom_impl import load_custom_impl


TASKS = ("go2osc_impulse", "go2osc")


def oscillator_config(task):
    if task not in TASKS:
        raise ValueError(f"Unsupported oscillator task: {task}")
    impl = load_custom_impl(task)
    cfg = DeployConfig(impl)
    cfg.ctrl_freq = impl.ctrl_freq
    cfg.kp, cfg.kd = impl.kp, impl.kd
    cfg.exp_moving_avg = impl.exp_moving_avg
    cfg.phase_frequency = getattr(impl, "phase_frequency", 2.0)
    cfg.command_limits = dict(impl.command_limits)
    cfg.validate()
    return cfg


def mlp(*sizes):
    layers = []
    for index, (inputs, outputs) in enumerate(zip(sizes, sizes[1:])):
        if index:
            layers.append(nn.ELU())
        layers.append(nn.Linear(inputs, outputs))
    return nn.Sequential(*layers)


class OscillatorActor(nn.Module):
    """Inference architecture for the 391/393-input unnormalized checkpoints."""

    def __init__(self, n):
        super().__init__()
        self.NN = mlp(n + 6, 256, 256, 128, 12)
        self.velocity_estimator = mlp(n, 128, 64, 2)
        self.grf_estimator = mlp(n, 128, 64, 4)

    def estimate(self, obs):
        return self.velocity_estimator(obs), F.softplus(self.grf_estimator(obs))

    def forward(self, obs):
        velocity, grf = self.estimate(obs)
        return self.NN(torch.cat((obs, velocity, grf), dim=-1))


def bundle_fields(cfg):
    return {
        "task_name": cfg.task_name,
        "obs_vector": cfg.obs_vector,
        "obs_sizes": {name: cfg.obs_sizes[name] for name in cfg.obs_vector},
        "scaling": _scaling_snapshot(cfg),
        "default_dof_pos": cfg.default_dof_pos.tolist(),
        "kp": cfg.kp,
        "kd": cfg.kd,
        "command_limits": cfg.command_limits,
        "ctrl_freq": cfg.ctrl_freq,
        "phase_frequency": cfg.phase_frequency,
        "exp_moving_avg": cfg.exp_moving_avg,
        "num_obs": cfg.obs_dim(),
        "num_actions": 12,
        "has_state_estimator": True,
    }


def export_checkpoint(task, checkpoint, destination):
    cfg = oscillator_config(task)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    weights = dict(state["actor_state_dict"])
    weights.pop("std", None)
    actor = OscillatorActor(cfg.obs_dim()).eval()
    actor.load_state_dict(weights)
    example = torch.zeros(cfg.obs_dim())
    with torch.no_grad():
        policy = torch.jit.trace_module(actor, {"forward": example, "estimate": example})
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    torch.jit.save(policy, out / POLICY_FILE)
    meta = bundle_fields(cfg)
    meta.update(policy_sha256=_sha256(out / POLICY_FILE), provenance={
        "checkpoint": Path(checkpoint).name, "iteration": state.get("iter"),
    })
    (out / META_FILE).write_text(json.dumps(meta, indent=2) + "\n")


def load_oscillator_bundle(path):
    path = Path(path)
    meta = json.loads((path / META_FILE).read_text())
    cfg = oscillator_config(meta["task_name"])
    for key, expected in bundle_fields(cfg).items():
        if meta.get(key) != expected:
            raise ValueError(f"Bundle {key} does not match {cfg.task_name}; re-export it")
    # The stock loader verifies the hash and accepts the twelve-action forward
    # method. The estimator is a separate TorchScript method.
    policy, _ = load_bundle(path, cfg.custom_impl)
    with torch.no_grad():
        velocity, grf = policy.estimate(torch.zeros(cfg.obs_dim()))
    if velocity.shape != (2,) or grf.shape != (4,):
        raise ValueError("Invalid oscillator state estimator output")
    cfg.bundle_meta = meta
    return policy, cfg
