"""Offline validation of the staged Go2 deployment controller and policy bundles."""

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from go2_deploy.deploy_config import DeployConfig
from go2_deploy.policy_bundle import config_from_meta, export_bundle, load_bundle
from go2_deploy.rl_controller import RLController, setup_actor
from go2_deploy.utility.deploy_utility import (
    InvalidPolicySample,
    PolicyTargetCycle,
    target_pos_to_lowcmd,
)
from go2_deploy.utility.import_custom_impl import load_custom_impl
from tests.unit_tests.test_deploy_optional_sdk import _without_sdk

TASK = "go2trot_staged_v2"
DEPLOY_ROOT = Path(__file__).resolve().parents[2]
SDK_ORDER = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
POLICIES = tuple(
    f"go2_final_staged_{condition}_seed_{seed}"
    for condition in (
        "baseline",
        "friction_lb_0p20",
        "friction_lb_0p40",
        "friction_lb_0p60",
        "noise_scale_1p00",
        "noise_scale_2p00",
        "noise_scale_4p00",
    )
    for seed in (42, 43)
)


def _cfg():
    return DeployConfig(load_custom_impl(TASK))


def _fake_controller(policy):
    cfg = _cfg()
    controller = SimpleNamespace(
        cfg=cfg,
        obs_vec_size=cfg.obs_dim(),
        rl_controller=RLController(cfg, policy),
        last_action=torch.zeros(2, 12),
        default_lowcmd=SimpleNamespace(
            motor_cmd=[SimpleNamespace(q=0.0, kp=0.0, kd=0.0) for _ in range(12)]
        ),
    )
    cycle = PolicyTargetCycle(cfg)
    cycle.reset(controller)
    return controller, cycle


def _lowstate(q, dq=None, gyro=None, quaternion=None):
    dq = [0.0] * 12 if dq is None else dq
    return SimpleNamespace(
        imu_state=SimpleNamespace(
            gyroscope=[0.0] * 3 if gyro is None else gyro,
            quaternion=[1.0, 0.0, 0.0, 0.0] if quaternion is None else quaternion,
        ),
        motor_state=[SimpleNamespace(q=q[idx], dq=dq[idx]) for idx in SDK_ORDER],
    )


def test_staged_controller_holds_targets_and_keeps_unsmoothed_residual():
    policy_calls = []

    def policy(obs):
        policy_calls.append(obs.clone())
        return torch.full((12,), 25.0)

    controller, cycle = _fake_controller(policy)
    cfg = controller.cfg
    msg = _lowstate(cfg.default_dof_pos.tolist())
    assert cfg.ctrl_freq == 100
    assert cfg.custom_impl.policy_frequency == 50
    assert cfg.exp_moving_avg is True
    assert (cfg.kp, cfg.kd) == (30, 2)

    action, target = cycle.step(controller, msg, torch.tensor([2.0, 0.5, 0.5]))
    assert len(policy_calls) == 1
    torch.testing.assert_close(policy_calls[0][6:9], torch.tensor([1 / 3, 0, 0]))
    torch.testing.assert_close(policy_calls[0][33:45], torch.zeros(12))
    torch.testing.assert_close(policy_calls[0][45:], torch.tensor([0.0, 1.0, 2.0]))
    upper = torch.tensor(cfg.custom_impl.joint_limits)[:, 1]
    torch.testing.assert_close(target, upper)
    phase = controller.phase

    held_action, held_target = cycle.step(controller, None, torch.tensor([-1.0, 1, 1]))
    assert len(policy_calls) == 1
    assert controller.phase == phase
    assert torch.equal(held_action, action)
    assert torch.equal(held_target, target)
    lowcmd = target_pos_to_lowcmd(controller, held_target)
    torch.testing.assert_close(
        torch.tensor([m.q for m in lowcmd.motor_cmd]), upper[SDK_ORDER]
    )
    assert [(m.kp, m.kd) for m in lowcmd.motor_cmd] == [(30, 2)] * 12

    cycle.step(controller, msg, torch.tensor([-1.0, 1, 1]))
    torch.testing.assert_close(policy_calls[1][6:9], torch.zeros(3))
    torch.testing.assert_close(policy_calls[1][33:45], torch.full((12,), 25.0))
    assert controller.phase > phase
    assert controller.gait_ramp == 0

    cycle.reset(controller)
    assert controller.phase == 0
    assert controller.gait_ramp == 0
    cycle.step(controller, msg, torch.zeros(3))
    torch.testing.assert_close(policy_calls[2][33:45], torch.zeros(12))


def test_staged_controller_rejects_invalid_sample_before_publishing():
    controller, cycle = _fake_controller(lambda obs: torch.full((12,), torch.nan))
    msg = _lowstate([0.0] * 12)
    with pytest.raises(InvalidPolicySample, match="No lowstate"):
        cycle.step(controller, None, torch.zeros(3))
    with pytest.raises(InvalidPolicySample, match="finite command"):
        cycle.step(controller, msg, torch.full((3,), torch.nan))
    with pytest.raises(InvalidPolicySample, match="Nonfinite.*observation"):
        cycle.step(controller, _lowstate([math.nan] * 12), torch.zeros(3))
    with pytest.raises(InvalidPolicySample, match="finite scaled policy actions"):
        cycle.step(controller, msg, torch.zeros(3))
    assert controller.phase == 0.0
    assert torch.count_nonzero(controller.last_action).item() == 0


def test_staged_controller_uses_diagonal_phase_and_blends_to_standing():
    controller, cycle = _fake_controller(lambda obs: torch.zeros(12))
    nom = controller.cfg.default_dof_pos
    msg = _lowstate(nom.tolist())
    stand = torch.zeros(3)
    walk = torch.tensor([1.0, 0.0, 0.0])
    _, target = cycle.step(controller, msg, stand)
    torch.testing.assert_close(target, nom)

    for _ in range(30):
        _, target = cycle.step(controller, msg, walk)
    leg_delta = (target - nom).view(4, 3)
    torch.testing.assert_close(leg_delta[0], leg_delta[3])
    torch.testing.assert_close(leg_delta[1], leg_delta[2])
    torch.testing.assert_close(leg_delta[0], -leg_delta[1])
    assert abs(leg_delta[0, 2]) > 0.01
    assert controller.gait_ramp == 1

    for _ in range(26):
        _, target = cycle.step(controller, msg, stand)
    torch.testing.assert_close(target, nom)
    assert controller.gait_ramp == 0


def test_main_control_loop_uses_staged_targets_and_existing_estop(monkeypatch):
    # Load the runtime wiring with inert SDK imports. Skip the initializer,
    # which would create the real channels, clients and threads.
    imports = {
        "go2_deploy.unitree_remote_controller": (
            "UnitreeRemoteController",
            "RCHandler",
        ),
        "go2_deploy.utility.csv_logger": ("CSVLogger",),
        "go2_deploy.utility.thread": ("RecurrentThread",),
        "unitree_sdk2py.core.channel": ("ChannelPublisher", "ChannelSubscriber"),
        "unitree_sdk2py.idl.unitree_go.msg.dds_": (
            "LowCmd_",
            "LowState_",
            "SportModeState_",
        ),
        "unitree_sdk2py.go2.sport.sport_client": ("SportClient",),
        "unitree_sdk2py.comm.motion_switcher.motion_switcher_client": (
            "MotionSwitcherClient",
        ),
        "unitree_sdk2py.utils.crc": ("CRC",),
    }
    for module, names in imports.items():
        stub = SimpleNamespace(**dict.fromkeys(names))
        monkeypatch.setitem(sys.modules, module, stub)

    runtime = runpy.run_module("go2_deploy.main_controller")
    main = runtime["MainController"].__new__(runtime["MainController"])
    actor_observations = []

    def policy(obs):
        actor_observations.append(obs.clone())
        return torch.full((12,), 25.0)

    controller, cycle = _fake_controller(policy)
    vars(main).update(vars(controller))
    main._init_buffers()
    main._policy_cycle = cycle
    main._reset_policy_cycle = True
    main._state = runtime["State"].CUSTOM_CTRL
    main._estop_flag = False
    main.kp_mult = main.kd_mult = 1.0
    main.last_lowstate_msg = _lowstate(main.cfg.default_dof_pos.tolist())
    main.remote_controller = SimpleNamespace(lin_vel_x=1.0, lin_vel_y=0.0, yaw_vel=0.0)
    main.crc = SimpleNamespace(Crc=lambda cmd: 42)
    main.csv_logger = SimpleNamespace(log_control=lambda *args: None)
    writes = []
    main.lowcmd_publisher = SimpleNamespace(
        Write=lambda cmd: writes.append([m.q for m in cmd.motor_cmd])
    )

    main._control_loop()
    main._control_loop()
    assert len(actor_observations) == 1
    upper = torch.tensor(main.cfg.custom_impl.joint_limits)[:, 1]
    assert writes == [upper[SDK_ORDER].tolist()] * 2
    assert [(m.kp, m.kd) for m in main.default_lowcmd.motor_cmd] == [(30, 2)] * 12

    main.last_lowstate_msg.imu_state.gyroscope[0] = math.nan
    main._control_loop()
    assert main._estop_flag
    assert len(writes) == 2


def test_legacy_bundle_keeps_default_action_contract(tmp_path):
    cfg = DeployConfig(load_custom_impl("go2trot"))
    assert type(cfg.custom_impl).__name__ == "Go2TrotBase"
    assert cfg.custom_impl.policy_frequency is None
    assert cfg.command_limits == {"lin_vel_x": 2.0, "lin_vel_y": 1.0, "yaw_vel": 3.0}
    assert cfg.ctrl_freq == 100 and cfg.exp_moving_avg
    assert (cfg.kp, cfg.kd) == (30, 2)
    actor = nn.Linear(48, 12)
    actor.num_obs, actor.num_actions = 48, 12
    meta_path = export_bundle(actor, cfg, tmp_path)
    meta = json.loads(Path(meta_path).read_text())
    assert "policy_control" not in meta
    restored, restored_cfg = load_bundle(tmp_path)
    obs = torch.linspace(-1, 1, 48)
    torch.testing.assert_close(restored(obs), actor(obs))
    assert restored_cfg.custom_impl.policy_frequency is None


def test_staged_config_rejects_incompatible_bundle_metadata(tmp_path):
    cfg = _cfg()
    actor = nn.Linear(48, 12)
    actor.num_obs, actor.num_actions = 48, 12
    path = export_bundle(actor, cfg, tmp_path)
    meta = json.loads(Path(path).read_text())
    assert config_from_meta(meta).custom_impl.policy_frequency == 50
    mismatch = deepcopy(meta)
    del mismatch["policy_control"]
    with pytest.raises(ValueError, match="policy_control"):
        config_from_meta(mismatch)
    mismatch = deepcopy(meta)
    mismatch["policy_control"]["gait_hz"] = 3
    with pytest.raises(ValueError, match="policy_control"):
        config_from_meta(mismatch)
    mismatch = deepcopy(meta)
    mismatch["scaling"]["commands"] = [1, 1, 1]
    with pytest.raises(ValueError, match="scale for commands"):
        config_from_meta(mismatch)
    with pytest.raises(ValueError, match="explicit --checkpoint-path"):
        setup_actor(deploy_cfg=cfg)


@pytest.fixture(scope="module")
def research_paths():
    root = os.environ.get("BIGREDGYM_TRAINING_ROOT")
    if not root:
        pytest.skip("set BIGREDGYM_TRAINING_ROOT to compare with the research checkout")
    training = Path(root).expanduser().resolve(strict=True)
    paths = {
        policy: training / "logs" / policy / "staged_research_v2" / "model_400.pt"
        for policy in POLICIES
    }
    missing = [path for path in paths.values() if not path.is_file()]
    assert not missing, f"Required final checkpoints are missing: {missing}"
    return training, paths


@pytest.fixture(scope="module")
def reference(research_paths, tmp_path_factory):
    training, paths = research_paths
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(training), str(training / "experiments" / "go2_friction")]
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(DEPLOY_ROOT / "tests" / "staged_go2_training_reference.py"),
            *map(str, paths.values()),
        ],
        env=env,
        cwd=tmp_path_factory.mktemp("training_reference"),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


def test_training_observations_and_targets_match_deployment(reference):
    replayed_action = torch.zeros(12)
    controller, cycle = _fake_controller(lambda obs: replayed_action)
    cfg = controller.cfg
    last_phase = 0.0
    wraps = 0
    clipping_seen = False
    for row in reference["trace"]:
        if row["reset_phase"] is not None:
            cycle.reset(controller)
            assert controller.phase == 0.0
            assert torch.count_nonzero(controller.last_action).item() == 0
            controller.phase = row["reset_phase"]
        elif row["phase"] < last_phase:
            wraps += 1
        assert controller.phase == pytest.approx(row["phase"], abs=1e-6)
        last_phase = row["phase"]

        replayed_action = torch.tensor(row["raw_action"])
        msg = _lowstate(row["q"], row["dq"], row["gyro"], row["quat_wxyz"])
        command = torch.tensor(row["command"])
        action, target = cycle.step(controller, msg, command)
        torch.testing.assert_close(
            controller.last_obs, torch.tensor(row["obs"]), atol=2e-6, rtol=0
        )
        torch.testing.assert_close(
            target, torch.tensor(row["target"]), atol=2e-6, rtol=0
        )
        torch.testing.assert_close(
            action, replayed_action * torch.tensor(cfg.DeployScaling.dof_pos_target)
        )
        assert controller.gait_ramp.item() == row["ramp"]
        clipping_seen |= row["clipped"] > 0
        assert torch.equal(cycle.step(controller, msg, command)[1], target)
    assert wraps >= 3
    assert clipping_seen


@pytest.mark.parametrize("policy", POLICIES)
def test_final_checkpoint_snapshots_and_export_parity(
    policy, research_paths, reference, tmp_path
):
    _, paths = research_paths
    path = paths[policy]
    archives = path.parent / "files" / "gym" / "envs"
    for file in ("go2/go2trot.py", "go2/go2trot_config.py", "go2/go2_config.py"):
        assert (archives / file).is_file(), path
    registry = (archives / "__init__.py").read_text()
    assert '"go2trot"' in registry
    assert '"go2trot_friction_controller"' not in registry
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    sidecar = json.loads((path.parent / "friction_experiment.json").read_text())
    assert checkpoint["controller_profile"] == sidecar["controller_profile"]

    cfg = _cfg()
    actor = setup_actor(deploy_cfg=cfg, checkpoint_path=path)
    assert actor.num_obs == 48 and actor.num_actions == 12
    assert not actor.training and all(not p.requires_grad for p in actor.parameters())
    for name, weight in actor.state_dict().items():
        assert torch.equal(weight, checkpoint["actor_state_dict"][name])

    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    meta_path = export_bundle(actor, cfg, tmp_path, {"checkpoint_sha256": digest})
    meta = json.loads(Path(meta_path).read_text())
    assert meta["provenance"]["checkpoint_sha256"] == digest
    assert meta["policy_control"]["profile"] == "staged_research_v2"
    assert meta["policy_control"]["actor_hz"] == 50
    loaded, loaded_cfg = load_bundle(tmp_path)
    with torch.no_grad():
        probes = torch.tensor(reference["probes"])
        actions = torch.stack([loaded(obs) for obs in probes])
    torch.testing.assert_close(
        actions, torch.tensor(reference["outputs"][policy]), atol=1e-6, rtol=0
    )
    assert loaded_cfg.obs_dim() == 48


def test_staged_export_cli_avoids_training_imports(research_paths, tmp_path):
    _, paths = research_paths
    args = [
        str(DEPLOY_ROOT / "scripts" / "export_go2_policy.py"),
        "--task",
        TASK,
        "--checkpoint-path",
        str(paths[POLICIES[0]]),
        "--name",
        "staged",
        "--out_root",
        str(tmp_path),
    ]
    result = _without_sdk(f"""
        import runpy

        class BlockTraining(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname in {{"gym.envs", "gym.utils.task_registry"}}:
                    raise AssertionError("Export imported the training environment")

        sys.meta_path.insert(0, BlockTraining())
        sys.argv = {args!r}
        runpy.run_path(sys.argv[0], run_name="__main__")
        assert "gym.envs" not in sys.modules
        assert "unitree_sdk2py" not in sys.modules
    """)
    assert result.returncode == 0, result.stderr
    meta = json.loads((tmp_path / "staged" / "deploy_meta.json").read_text())
    assert meta["task_name"] == TASK
    assert meta["provenance"]["checkpoint_path"] == str(paths[POLICIES[0]])
    assert (tmp_path / "staged" / "policy.pt").is_file()
