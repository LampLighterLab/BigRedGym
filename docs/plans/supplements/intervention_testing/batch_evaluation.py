"""Study wrapper: pre-reset physical metrics, without changing controller code."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import torch

from scripts.test_intervention import parser, run, strict_json, task_registry
from gym.utils.helpers import class_to_dict
from learning.intervention.helpers.observations import Go2TrotAdapter


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--contact-reference", type=Path, required=True)
    options, remaining = cli.parse_known_args()
    args = parser().parse_args(remaining)
    spec = json.loads(options.contact_reference.read_text())["reward_spec"]
    original_make = task_registry.make_env
    environments = []
    measurements = []
    initial_states = []

    def make(*positional, **keywords):
        env = original_make(*positional, **keywords)
        if environments:
            raise ValueError("study supports one evaluator, no rollout environments")
        original_step = env.step
        environments.append((env, original_step))
        n = env.num_envs
        active = torch.ones(n, dtype=torch.bool, device=env.device)
        totals = {
            name: torch.zeros(n, dtype=torch.float64, device=env.device)
            for name in ("steps", "height_sum", "tracking_sum", "contact_exceed_steps")
        }
        terminated = torch.zeros_like(active)
        timed_out = torch.zeros_like(active)
        foot_ids = [env._backend.body_names.index(name) for name in spec["foot_names"]]
        thresholds = torch.tensor(spec["thresholds_bw"], device=env.device)
        h = hashlib.sha256()
        for field in (
            env.root_states,
            env.dof_pos,
            env.dof_vel,
            env.p_gains,
            env.d_gains,
            env._backend.link_mass,
        ):
            h.update(field.detach().cpu().numpy().tobytes())
        metadata = {
            "initial_state_hash": h.hexdigest(),
            "dt": env.dt,
            "contact_reference": str(options.contact_reference.resolve()),
            "contact_spec": spec,
            "elapsed_step_seconds": 0.0,
        }

        snapshot = Go2TrotAdapter(env).capture()
        initial = {}
        for prefix, fields in (
            ("integration", snapshot.native.integration),
            ("parameters", snapshot.native.model_parameters),
            ("task", snapshot.task),
        ):
            initial.update(
                {f"{prefix}/{k}": v.detach().cpu().clone() for k, v in fields.items()}
            )
        initial_states.append(initial)
        metadata["initial_config_sha256"] = hashlib.sha256(
            json.dumps(class_to_dict(env.cfg), sort_keys=True).encode()
        ).hexdigest()

        def step():
            started = time.perf_counter()
            result = original_step()
            # Count only each world's first episode. Later resets would no longer
            # represent matched starting conditions across different controllers.
            load = env.contact_forces.reshape(n, -1, 3)[:, foot_ids, 2] / env.bodyweight
            exceed = (load > thresholds).any(dim=-1)
            tracking = torch.linalg.vector_norm(
                env.base_lin_vel[:, :2] - env.commands[:, :2], dim=-1
            )
            totals["steps"].add_(active)
            totals["height_sum"].add_(torch.where(active, env.root_states[:, 2], 0))
            totals["tracking_sum"].add_(torch.where(active, tracking, 0))
            totals["contact_exceed_steps"].add_(active & exceed)
            terminated.logical_or_(active & env.terminated)
            timed_out.logical_or_(active & env.timed_out)
            active.logical_and_(~(env.terminated | env.timed_out))
            metadata["elapsed_step_seconds"] += time.perf_counter() - started
            return result

        env.step = step
        measurements.append((metadata, totals, terminated, timed_out, active))
        return env

    task_registry.make_env = make
    try:
        summary = run(args)
        metadata, totals, terminated, timed_out, active = measurements[0]
        report = {
            **metadata,
            "seed": args.seed,
            "method": args.method,
            "batch_size": args.batch_size,
            "summary": summary,
            "first_episode": {k: v.cpu().tolist() for k, v in totals.items()},
            "terminated": terminated.cpu().tolist(),
            "timed_out": timed_out.cpu().tolist(),
            "censored_at_horizon": active.cpu().tolist(),
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        if args.method == "cbf":
            import jax

            report["jax_memory_stats"] = jax.devices("gpu")[0].memory_stats()
        (args.output / "episodes.json").write_text(strict_json(report) + "\n")
        torch.save(initial_states[0], args.output / "initial-state.pt")
        print(json.dumps(summary, indent=2))
    finally:
        task_registry.make_env = original_make
        for env, original_step in environments:
            env.step = original_step


if __name__ == "__main__":
    main()
