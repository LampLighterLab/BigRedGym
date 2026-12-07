"""A policy bundle keeps a network together with everything that must match it.

Layout of a bundle directory:

    policy.pt           TorchScript actor (obs normalization traced in)
    deploy_meta.json    obs layout, scaling, posture, gains, provenance, hash

Deploying from a bundle means the obs/action scaling can never drift away
from the weights it was trained with, even if the training config changes.
"""

import copy
import hashlib
import json
import os
from datetime import datetime

import torch

from go2_deploy.deploy_config import DeployConfig
from go2_deploy.utility.import_custom_impl import load_custom_impl

META_FILE = "deploy_meta.json"
POLICY_FILE = "policy.pt"
NUM_ACTIONS = 12
ACTION_SCALE_KEY = "dof_pos_target"


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _as_number_or_list(value):
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    return float(value)


def _scaling_snapshot(cfg):
    """Every scale the obs builder and action path read, as plain numbers."""
    keys = list(cfg.obs_vector) + [ACTION_SCALE_KEY]
    return {
        key: _as_number_or_list(getattr(cfg.DeployScaling, key, 1.0)) for key in keys
    }


def _save_torchscript(actor, path):
    # Trace a CPU eval copy: eval() freezes the obs_rms statistics in the graph.
    # (Actor.export also writes ONNX, which needs onnxscript; the robot doesn't.)
    model = copy.deepcopy(actor).to("cpu").eval()
    if hasattr(model, "estimate"):
        class PolicyAndEstimates(torch.nn.Module):
            def __init__(self, policy):
                super().__init__()
                self.policy = policy

            def forward(self, obs):
                action = self.policy(obs)
                velocity, grf = self.policy.estimate(obs)
                return torch.cat((action, velocity, grf), dim=-1)

        model = PolicyAndEstimates(model)
    with torch.no_grad():
        traced = torch.jit.trace(model, torch.zeros(actor.num_obs))
    torch.jit.save(traced, path)


def export_bundle(actor, cfg, out_dir, provenance=None):
    """Write actor + cfg as a bundle. Returns the path to deploy_meta.json."""
    if actor.num_obs != cfg.obs_dim():
        raise ValueError(
            f"actor takes {actor.num_obs} obs, but cfg.obs_vector gives {cfg.obs_dim()}"
        )
    os.makedirs(out_dir, exist_ok=True)
    policy_path = os.path.join(out_dir, POLICY_FILE)
    _save_torchscript(actor, policy_path)
    meta = {
        "task_name": cfg.task_name,
        "obs_vector": list(cfg.obs_vector),
        "obs_sizes": {obs: cfg.obs_sizes[obs] for obs in cfg.obs_vector},
        "scaling": _scaling_snapshot(cfg),
        "default_dof_pos": _as_number_or_list(cfg.default_dof_pos),
        "phase_frequency": cfg.phase_frequency,
        "kp": cfg.kp,
        "kd": cfg.kd,
        "command_limits": dict(cfg.command_limits),
        "num_obs": actor.num_obs,
        "num_actions": actor.num_actions,
        "has_state_estimator": hasattr(actor, "estimate"),
        "policy_sha256": _sha256(policy_path),
        "provenance": {
            "exported_at": datetime.now().isoformat(),
            **(provenance or {}),
        },
        "implementation": cfg.task_name,
        "ctrl_freq": cfg.ctrl_freq,
        "exp_moving_avg": cfg.exp_moving_avg,
    }
    meta_path = os.path.join(out_dir, META_FILE)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return meta_path


def config_from_meta(meta, custom_impl=None):
    """DeployConfig with every policy-coupled field taken from the bundle.

    Deploy-only settings (ctrl_freq, EMA, logging) keep their DeployConfig
    defaults. Missing keys raise KeyError on purpose.
    """
    task_name = meta["task_name"]
    if custom_impl is None:
        custom_impl = load_custom_impl(task_name)
    cfg = DeployConfig(custom_impl)
    if meta.get("implementation", task_name) != cfg.task_name:
        raise ValueError("Incorrect controller implementation")
    if task_name != cfg.task_name:
        raise ValueError("Incorrect policy task")

    if meta["obs_vector"] != cfg.obs_vector:
        raise ValueError("Observation layout mismatch")

    if meta.get("ctrl_freq", cfg.ctrl_freq) != cfg.ctrl_freq:
        raise ValueError("Control frequency mismatch")

    if meta.get("exp_moving_avg", cfg.exp_moving_avg) != cfg.exp_moving_avg:
        raise ValueError("Action smoothing mismatch")

    cfg.task_name = meta["task_name"]
    cfg.obs_vector = list(meta["obs_vector"])
    cfg.obs_sizes = dict(meta["obs_sizes"])
    cfg.default_dof_pos = torch.tensor(meta["default_dof_pos"])
    cfg.phase_frequency = meta.get("phase_frequency", cfg.phase_frequency)
    cfg.kp = meta["kp"]
    cfg.kd = meta["kd"]
    cfg.command_limits = dict(meta["command_limits"])

    scaling = meta["scaling"]
    for key in cfg.obs_vector + [ACTION_SCALE_KEY]:
        if key not in scaling:
            raise KeyError(f"bundle has no scaling for '{key}'")
    cfg.DeployScaling = type("DeployScaling", (), dict(scaling))

    cfg.bundle_meta = meta
    cfg.validate()
    return cfg


def load_bundle(bundle_dir, custom_impl=None):
    """Returns (policy, cfg). Raises if the bundle is inconsistent."""
    with open(os.path.join(bundle_dir, META_FILE)) as f:
        meta = json.load(f)

    policy_path = os.path.join(bundle_dir, POLICY_FILE)
    if _sha256(policy_path) != meta["policy_sha256"]:
        raise ValueError(f"{policy_path} does not match the hash in {META_FILE}")

    cfg = config_from_meta(meta, custom_impl)
    if cfg.obs_dim() != meta["num_obs"]:
        raise ValueError(
            f"obs_vector adds up to {cfg.obs_dim()} values, "
            f"but the policy expects {meta['num_obs']}"
        )

    policy = torch.jit.load(policy_path, map_location="cpu").eval()
    with torch.no_grad():
        action = policy(torch.zeros(cfg.obs_dim()))
    expected = NUM_ACTIONS + (6 if meta.get("has_state_estimator", False) else 0)
    if action.shape != (expected,):
        raise ValueError(f"policy output shape {tuple(action.shape)} != ({expected},)")

    return policy, cfg
