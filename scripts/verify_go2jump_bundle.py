"""Compare an exported Go2 jump actor and controller contract to its training run."""

import argparse
import json
from pathlib import Path

import torch

from go2_deploy.policy_bundle import load_bundle
from learning.modules.actor import Actor


def verify(bundle, run, iteration, check_local_settings=False):
    policy, deploy = load_bundle(bundle)
    metadata = json.loads((run / "branch_metadata.json").read_text())
    env, train = metadata["env_cfg"], metadata["train_cfg"]
    control = env["control"]
    impl = deploy.custom_impl
    if metadata["task"] != "go2jump" or metadata["experiment"] != "B":
        raise ValueError("Only hardware-controller experiment B is eligible")
    if (
        control["stiffness"] != dict.fromkeys(("hip", "thigh", "calf"), deploy.kp)
        or control["damping"] != dict.fromkeys(("hip", "thigh", "calf"), deploy.kd)
        or deploy.kp != impl.KP
        or deploy.kd != impl.KD
        or control["ctrl_frequency"] != impl.CONTROL_HZ
        or train["actor"]["frequency"] != impl.CONTROL_HZ
        or control["action_ema_enabled"] is not impl.EMA_ENABLED
        or deploy.task_name != metadata["task"]
        or deploy.obs_vector != train["actor"]["obs"]
    ):
        raise ValueError("Saved training and bundle controller contracts differ")
    if check_local_settings and (
        deploy.ctrl_freq != impl.CONTROL_HZ
        or deploy.exp_moving_avg is not impl.EMA_ENABLED
    ):
        raise ValueError("Set local DeployConfig to 100 Hz and exp_moving_avg=False")
    for key in deploy.obs_vector + ["dof_pos_target"]:
        torch.testing.assert_close(
            torch.as_tensor(getattr(deploy.DeployScaling, key, 1.0)).float(),
            torch.as_tensor(env["scaling"].get(key, 1.0)).float(),
        )
    angles = env["init_state"]["default_joint_angles"]
    torch.testing.assert_close(
        deploy.default_dof_pos,
        torch.tensor([angles[f"{j}_joint"] for j in ("hip", "thigh", "calf")] * 4),
    )
    actor = Actor(47, 12, **train["actor"])
    checkpoint = torch.load(
        run / f"model_{iteration}.pt", weights_only=True, map_location="cpu"
    )
    if checkpoint["iter"] != iteration:
        raise ValueError("Checkpoint iteration mismatch")
    actor.load_state_dict(checkpoint["actor_state_dict"])
    with torch.inference_mode():
        x = torch.randn(128, 47, generator=torch.Generator().manual_seed(17))
        torch.testing.assert_close(policy(x), actor.act_inference(x), rtol=0, atol=0)
    print(
        f"Verified update {iteration}, PD {deploy.kp}/{deploy.kd} "
        "and 128 actor outputs (12 joints each)."
    )
    print(
        "Required onboard: 100 Hz, exp_moving_avg=False, gain multipliers 1. "
        f"Local: {deploy.ctrl_freq} Hz, exp_moving_avg={deploy.exp_moving_avg}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=int)
    parser.add_argument("--check-local-settings", action="store_true")
    args = parser.parse_args()
    verify(args.bundle, args.run, args.checkpoint, args.check_local_settings)
