"""Export a trained Go2 run as a policy bundle for onboard deployment.

Run on the PC. Standard Go2Trot runs use the training snapshot:

    uv run --frozen python scripts/export_go2_policy.py --task go2trot --name trot_v1
    uv run --frozen python scripts/export_go2_policy.py --task go2trot --name trot_v1 \
        --run_name <run>

Standalone staged Go2Trot policies use an explicit checkpoint:

    uv run --frozen python scripts/export_go2_policy.py --task go2trot_staged_v2 \
        --name staged_v2 --checkpoint-path /path/to/model_400.pt

Writes logs/policies/<name>/ (policy.pt, deploy_meta.json).
The bundle records the deployment configuration in effect at export time.
"""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path

from go2_deploy.deploy_config import DeployConfig
from go2_deploy.policy_bundle import export_bundle
from go2_deploy.rl_controller import setup_actor
from go2_deploy.utility.import_custom_impl import load_custom_impl

DEFAULT_OUT_ROOT = os.path.join("logs", "policies")


def git_commit():
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="Bundle name")
    parser.add_argument(
        "--task",
        required=True,
        help="Task name, e.g. go2trot (selects the custom_impl)",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--run_name", help="Training run in logs/<task>/ (default: latest)"
    )
    source.add_argument(
        "--checkpoint-path", type=Path, help="Checkpoint for a standalone task"
    )
    parser.add_argument("--out_root", default=DEFAULT_OUT_ROOT)
    args = parser.parse_args()

    custom_impl = load_custom_impl(args.task)
    cfg = DeployConfig(custom_impl)
    actor = setup_actor(args.run_name, cfg, checkpoint_path=args.checkpoint_path)
    out_dir = os.path.join(args.out_root, args.name)
    provenance = {"run_dir": cfg.run_dir, "git_commit": git_commit()}
    if args.checkpoint_path is not None:
        checkpoint_path = args.checkpoint_path.resolve()
        with checkpoint_path.open("rb") as checkpoint:
            provenance["checkpoint_sha256"] = hashlib.file_digest(
                checkpoint, "sha256"
            ).hexdigest()
        provenance["checkpoint_path"] = str(checkpoint_path)
    meta_path = export_bundle(actor, cfg, out_dir, provenance)
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
