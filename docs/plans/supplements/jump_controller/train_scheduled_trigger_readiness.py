"""V36: bounded fresh scheduled-trigger readiness study, exactly 1000 updates.

The study keeps V31's fresh aligned initialization and V34/V35 reward, controller
and height-gate settings, but arms the training scheduler with
``ready_or_terminate``: at the scheduled 0.3 + U[0, 1] s command boundary the
world either launches from the current height-inclusive ready predicate or
records a terminal readiness failure (outcome 4). No timeout and no extra
penalty are added, and deployment's manual trigger path remains ungated.
Seed 17, CUDA/2048 worlds. CPU/two-world preparation audits initialization and
never learns. No parent, resume, checkpoint or budget CLI exists.
"""

import argparse
import json
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import torch  # noqa: E402

from docs.plans.supplements.jump_controller import (  # noqa: E402
    train_fresh_settling as fresh,
)
from docs.plans.supplements.jump_controller.finetune_readiness import (  # noqa: E402
    _require_equal,
    _sha256,
    _source_hashes,
)
from gym.utils.helpers import class_to_dict  # noqa: E402
from gym.utils.original_cfg import original_cfg_source_dir  # noqa: E402
from scripts import train  # noqa: E402


ROOT = fresh.ROOT
UPDATES = fresh.UPDATES
STUDY_KIND = "scheduled_trigger_readiness_fresh"
STUDY_IDENTIFIER = "v36_scheduled_trigger_readiness_fresh"
SELECTORS = fresh.SELECTORS.copy()
WEIGHTS = fresh.WEIGHTS.copy()
ALGORITHM = fresh.ALGORITHM.copy()
FRESH_FLAGS = fresh.FRESH_FLAGS.copy()
HEIGHT_GATE = {
    "standing_height": 0.319,
    "stable_height_tolerance": 0.04,
}
TRIGGER_GATE = {
    "auto_trigger_delay": 0.3,
    "auto_wait_range": [0.0, 1.0],
}
TRIGGER_MODE = "ready_or_terminate"
TRIGGER_CONTRACT = {
    "mode": TRIGGER_MODE,
    "scheduled_delay_s": 0.3,
    "wait_range_s": [0.0, 1.0],
    "failure_outcome": 4,
    "failure_is_terminal": True,
    "failure_is_timeout": False,
    "failure_added_penalty": 0.0,
    "readiness_predicate": "current_ready_predicate",
    "deployment_manual_triggers_gated": False,
}
SAFETY_GAIN_CAVEAT = (
    "Simulation PD 80/2 is an explicit exception to deployment's 30/2 gains; "
    "this study does not calibrate or authorize hardware use."
)


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run_name", "--run-name", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=2048)
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args(argv)
    options.max_iterations = UPDATES
    device = torch.device(options.device)
    if device.type not in ("cpu", "cuda") or options.num_envs <= 0:
        parser.error("requires cpu/cuda and positive num_envs")
    if options.prepare_only:
        if device.type != "cpu" or options.num_envs != 2:
            parser.error("preparation requires --device cpu --num_envs 2")
    elif device.type != "cuda" or options.num_envs != 2048:
        parser.error("training requires CUDA/2048 worlds")
    name = options.run_name
    if not name.strip() or name in (".", "..") or Path(name).name != name:
        parser.error("run name must be a nonempty directory label")
    if any(
        path.name.endswith(f"_{name}") for path in (ROOT / "logs/go2jump").glob("*")
    ):
        raise FileExistsError(f"Run label already exists: {name}")
    return options


def audit_gate_fields(config, *, label="jump"):
    """Require the pinned height/trigger fields; absence is never a fallback."""
    fields = class_to_dict(config)
    for name, value in {**HEIGHT_GATE, **TRIGGER_GATE}.items():
        if name not in fields:
            raise RuntimeError(f"Missing required field {label}.{name}")
        _require_equal(fields[name], value, f"{label}.{name}")
    return {
        "standing_height": fields["standing_height"],
        "stable_height_tolerance": fields["stable_height_tolerance"],
        "auto_trigger_delay": fields["auto_trigger_delay"],
        "auto_wait_range": fields["auto_wait_range"],
    }


def audit_config_gate(env):
    _require_equal(env.jump.goal_height_range, [0.45, 0.65], "goal_height_range")
    return audit_gate_fields(env.jump)


def build_configs(options):
    """Reuse V31's immutable fresh setup, then pin the V36 gate fields."""
    env, cfg = fresh.build_configs(options)
    audit_config_gate(env)
    return env, cfg


def make_setup_args(options):
    """Keep V31's fixed setup flags: no resume/load/checkpoint/budget inputs."""
    return fresh.make_setup_args(options)


def arm_scheduled_trigger(env):
    """Select the training-only trigger mode and prove the core honored it.

    The API check is an explicit boundary: a stale core must fail before any
    optimizer iteration rather than silently run the permissive legacy scheduler.
    """
    env.set_scheduled_training_trigger(TRIGGER_MODE)
    _require_equal(
        env.scheduled_training_trigger, TRIGGER_MODE, "scheduled_training_trigger"
    )


def audit_runner(runner, cfg, expected_env, expected_train, options):
    arm_scheduled_trigger(runner.env)
    geometry, sigma = fresh.audit_runner(
        runner, cfg, expected_env, expected_train, options
    )
    _require_equal(
        runner.env.scheduled_training_trigger,
        TRIGGER_MODE,
        "runtime.scheduled_training_trigger",
    )
    audit_gate_fields(runner.env.cfg.jump, label="runtime.jump")
    return geometry, sigma


def main(argv=None):
    options = parse_options(argv)
    env, cfg = build_configs(options)
    expected_env, expected_train = fresh.runtime_expectations(env, cfg)
    args = fresh.make_setup_args(options)
    for name, value in {
        "resume": False,
        "original_cfg": False,
        "load_run": None,
        "checkpoint": None,
    }.items():
        _require_equal(vars(args)[name], value, f"args.{name}")
    cfg, runner = train.setup(args, env, cfg)
    try:
        geometry, sigma = audit_runner(
            runner, cfg, expected_env, expected_train, options
        )
        log_dir = Path(cfg.log_dir)
        fresh.audit_current_snapshot(log_dir)
        gate = audit_gate_fields(runner.env.cfg.jump, label="runtime.jump")
        metadata = {
            "study_kind": STUDY_KIND,
            "study_identifier": STUDY_IDENTIFIER,
            "branch": "concave_launch",
            **SELECTORS,
            "scheduled_training_trigger": runner.env.scheduled_training_trigger,
            "scheduled_trigger_contract": TRIGGER_CONTRACT,
            "height_gate": {name: gate[name] for name in HEIGHT_GATE},
            "trigger_gate": {name: gate[name] for name in TRIGGER_GATE},
            "starting_iteration": runner.it,
            "starting_timesteps": runner.tot_timesteps,
            "additional_updates": UPDATES,
            "final_iteration": UPDATES,
            "prepare_only": options.prepare_only,
            "checkpoint_loaded": False,
            "optimizer_restored": False,
            "fresh_optimizer_states_empty": True,
            "fresh_initial_sigma": sigma,
            "sigma_intervention": None,
            "simulator_rng": (
                "fresh worlds/counters and RNG seed 17; not trajectory resume"
            ),
            "study_settings": {
                "controller_contract": "deploy_v1",
                "goal_height_range": runner.env.cfg.jump.goal_height_range,
                "weights": WEIGHTS,
                "simulation_pd": [80.0, 2.0],
                "deployment_pd_reference": [30.0, 2.0],
                "simulation_gain_exception": True,
                "safety_gain_caveat": SAFETY_GAIN_CAVEAT,
                "action_ema_tau_s": runner.env.cfg.control.action_ema_tau,
            },
            "env_cfg": class_to_dict(runner.env.cfg),
            "train_cfg": class_to_dict(cfg),
            "active_reward_config": runner.critic_cfg["reward"],
            "rollout_geometry": geometry,
            "active_source_hashes": {
                folder: _source_hashes(ROOT / folder)
                for folder in ("gym", "learning", "scripts")
            },
            "snapshot_source_hashes": _source_hashes(original_cfg_source_dir(log_dir)),
            "launcher_sha256": _sha256(Path(__file__)),
            "command": shlex.join(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    *(sys.argv[1:] if argv is None else argv),
                ]
            ),
            "arguments": vars(options),
        }
        (log_dir / "branch_metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n"
        )
        print(f"RUN_DIR={log_dir}", flush=True)
        if not options.prepare_only:
            train.train(cfg, runner)
    finally:
        runner.env._backend.close()


if __name__ == "__main__":
    main()
