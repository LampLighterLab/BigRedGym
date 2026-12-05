"""Headless input/dispatch oracles; these do not establish GUI or policy quality."""

from threading import Thread, get_ident
from types import SimpleNamespace

import pytest
import torch

from gym.utils.interfaces.MujocoJumpKeyboardInterface import (
    MujocoJumpKeyboardInterface,
    VsimJumpKeyboardInterface,
)
from scripts import play


class Jump:
    num_envs = 1
    device = "cpu"
    max_episode_length = 1

    def __init__(self):
        self._backend = SimpleNamespace(_viewer_overlay_fn=None)
        self.ready = torch.ones(1, dtype=torch.bool)
        self.active = torch.zeros(1, dtype=torch.bool)
        self.outcome = torch.zeros(1, dtype=torch.int)
        self.goal_height = torch.full((1, 1), 0.45)
        self.time_since_trigger = torch.zeros(1)
        self.peak_height = torch.zeros(1)
        self.timed_out = torch.zeros(1, dtype=torch.bool)
        self.terminated = torch.zeros(1, dtype=torch.bool)
        self.accepted = 0
        self.interactive = False
        self.mutation_threads = []

    def set_interactive_mode(self):
        self.interactive = True

    def trigger(self, mask, heights):
        self.mutation_threads.append(get_ident())
        assert mask.shape == (1,) and mask.dtype == torch.bool
        assert heights.shape == (1, 1)
        accepted = mask & self.ready & ~self.active
        self.goal_height[accepted] = heights[accepted]
        self.active[accepted] = True
        self.ready[accepted] = False
        self.accepted += int(accepted.sum())
        return accepted

    def _reset_idx(self, mask):
        assert mask.dtype == torch.bool
        self.active[mask] = False
        self.ready[mask] = True
        self.outcome[mask] = 0
        self.timed_out[mask] = False
        self.terminated[mask] = False


def test_viewer_teardown_joins_owned_threads_before_backend_close():
    events = []
    thread = SimpleNamespace(
        join=lambda timeout: events.append(("join", timeout)),
        is_alive=lambda: False,
    )
    env = SimpleNamespace(
        _backend=SimpleNamespace(
            _viewer=SimpleNamespace(close=lambda: events.append("viewer close")),
            close=lambda: events.append("backend close"),
        ),
        _jump_viewer_threads=(thread,),
    )
    play.close_jump_playback(env)
    assert events == ["viewer close", ("join", 10.0), "backend close"]


def test_viewer_teardown_does_not_hide_stuck_render_thread():
    env = SimpleNamespace(
        _backend=SimpleNamespace(_viewer=None),
        _jump_viewer_threads=(
            SimpleNamespace(join=lambda timeout: None, is_alive=lambda: True),
        ),
    )
    with pytest.raises(RuntimeError, match="did not shut down"):
        play.close_jump_playback(env)


def test_input_is_queued_and_only_sim_thread_mutates():
    env = Jump()
    ui = MujocoJumpKeyboardInterface(env)
    thread = Thread(target=lambda: [ui._on_key(key) for key in (298, 299)])
    thread.start()
    thread.join()
    assert ui.pending_height == 0.55
    assert env.accepted == 0
    ui.drain()
    assert ui.pending_height == 0.57
    assert env.accepted == 1
    assert env.mutation_threads == [get_ident()]
    assert env.interactive


@pytest.mark.parametrize("key,expected", [(297, 0.45), (298, 0.65)])
def test_bounds_and_bounded_queue(key, expected):
    ui = MujocoJumpKeyboardInterface(Jump())
    for _ in range(1000):
        ui._on_key(key)
    assert ui._pending.qsize() == 128
    ui.drain()
    assert ui.pending_height == expected
    assert ui._pending.empty()
    assert "height limit" in ui.last_input


def test_latched_goal_reject_repeated_triggers_and_native_keys():
    env = Jump()
    ui = MujocoJumpKeyboardInterface(env)
    for key in (32, ord("+"), ord("-"), ord("="), 299, 298, 299, 299):
        ui._on_key(key)
    ui.drain()
    assert env.accepted == 1
    assert env.goal_height.item() == pytest.approx(0.55)
    assert ui.pending_height == 0.57
    assert "rejected" in ui.last_input
    assert "Pending: 0.57" in ui.status_text()
    assert "Latched goal: 0.55" in ui.status_text()


@pytest.mark.parametrize("flag", ["timed_out", "terminated"])
def test_rearm_preserves_pending_and_does_not_defer_rejected_trigger(flag):
    env = Jump()
    ui = MujocoJumpKeyboardInterface(env)
    ui._on_key(299)
    ui.drain()
    env.outcome[:] = 2
    setattr(env, flag, torch.ones(1, dtype=torch.bool))
    ui._on_key(298)
    ui._on_key(299)
    ui.drain()
    ui.reset_finished()
    assert ui.pending_height == 0.57
    assert "fail goal=0.55" in ui.last_trial
    ui.drain()
    assert not env.active.any()
    assert env.accepted == 1
    ui._on_key(299)
    ui.drain()
    assert env.accepted == 2
    assert env.goal_height.item() == pytest.approx(0.57)


def test_not_ready_trigger_is_discarded():
    env = Jump()
    env.ready[:] = False
    ui = MujocoJumpKeyboardInterface(env)
    ui._on_key(299)
    ui.drain()
    env.ready[:] = True
    ui.drain()
    assert env.accepted == 0


class DeployJump(Jump):
    _deploy_aligned = True

    def __init__(self):
        super().__init__()
        self.jump_armed = torch.zeros(1, dtype=torch.bool)
        self.time_since_trigger[:] = -1
        self.physical_state = torch.tensor([0.33])

    def rearm(self, mask):
        self.mutation_threads.append(get_ident())
        self.jump_armed[mask] = True
        self.active[mask] = False
        self.ready[mask] = False
        self.outcome[mask] = 0
        self.time_since_trigger[mask] = -1

    def trigger(self, mask, heights):
        self.mutation_threads.append(get_ident())
        accepted = mask & self.jump_armed & ~self.active & (self.outcome == 0)
        self.goal_height[accepted] = heights[accepted]
        self.active[accepted] = True
        self.jump_armed[accepted] = False
        self.time_since_trigger[accepted] = 0
        self.accepted += int(accepted.sum())
        return accepted


def test_deploy_ready_without_arming_rejects_and_does_not_queue_trigger():
    env = DeployJump()
    ui = MujocoJumpKeyboardInterface(env)
    ui._on_key(299)
    ui.drain()
    assert env.accepted == 0
    assert "not armed" in ui.last_input
    assert "Armed: False" in ui.status_text()
    ui._on_key(301)
    ui.drain()
    assert env.jump_armed.all()
    assert "Armed: True" in ui.status_text()
    assert env.accepted == 0
    assert env.time_since_trigger.item() == -1
    # deploy_v1 uses explicit arming, not physical readiness, as permission.
    assert not env.ready.any()
    ui._on_key(299)
    ui.drain()
    assert env.accepted == 1
    assert not env.jump_armed.any()
    assert env.time_since_trigger.item() == 0


def test_deploy_rearm_is_queued_resets_actor_timer_and_preserves_physics_and_goal():
    env = DeployJump()
    env.active[:] = True
    env.time_since_trigger[:] = 2
    ui = MujocoJumpKeyboardInterface(env)
    thread = Thread(target=lambda: ui._on_key(301))
    thread.start()
    thread.join()
    assert env.active.all()
    assert env.time_since_trigger.item() == 2
    ui.drain()
    assert not env.active.any()
    assert env.jump_armed.all()
    assert env.time_since_trigger.item() == -1
    assert env.physical_state.item() == pytest.approx(0.33)
    assert env.goal_height.item() == pytest.approx(0.45)
    assert ui.pending_height == 0.55
    assert env.mutation_threads == [get_ident()]


@pytest.mark.parametrize("flag", ["timed_out", "terminated"])
def test_deploy_rearm_does_not_bypass_finished_trial_reset(flag):
    env = DeployJump()
    getattr(env, flag)[:] = True
    ui = MujocoJumpKeyboardInterface(env)
    ui._on_key(301)
    ui.drain()
    assert not env.jump_armed.any()
    assert "trial finished" in ui.last_input


def test_legacy_rearm_key_is_a_noop():
    env = Jump()
    ui = MujocoJumpKeyboardInterface(env)
    ui._on_key(301)
    ui.drain()
    assert env.accepted == 0
    assert "requires deploy_v1" in ui.last_input


def test_overlay_shows_legend_and_state():
    env = Jump()
    MujocoJumpKeyboardInterface(env)
    texts = []
    env._backend._viewer_overlay_fn(SimpleNamespace(set_texts=texts.append))
    assert "F8/F9" in texts[0][2]
    assert "F10" in texts[0][2]
    assert "Ready: True | Active: False | Outcome: pending" in texts[0][2]


def test_no_keyboard_keeps_overlay_without_installing_input():
    env = Jump()
    MujocoJumpKeyboardInterface(env, keyboard=False)
    assert env._backend._viewer_key_callback is None
    assert callable(env._backend._viewer_overlay_fn)


def test_parser_keeps_generic_defaults_and_jump_defaults_to_one():
    args = play.get_play_args(["--task", "go2trot"])
    assert args.num_envs == 32
    assert args.keyboard and not args.headless and args.device == "cpu"
    args = play.get_play_args(["--task", "go2jump", "--no-keyboard", "--headless"])
    assert args.num_envs == 1
    assert not args.keyboard and args.headless
    assert play.get_play_args(["--task", "go2jump", "--num_envs", "2"]).num_envs == 2


@pytest.mark.parametrize(
    "options", [["--num_envs", "2"], ["--device", "cuda:0"], ["--backend", "vsim"]]
)
def test_unsupported_jump_mode_fails_before_constructing_simulator(options):
    args = play.get_play_args(["--task", "go2jump", *options])
    with pytest.raises(ValueError, match="MuJoCo CPU or VSim CUDA"):
        play.setup(args)


@pytest.mark.parametrize(
    "task,original,backend",
    [
        ("go2jump", False, "mujoco"),
        ("go2jump", True, "mujoco"),
        ("go2jump_standing_reference", True, "mujoco"),
        ("go2jump_standing_reference", True, "vsim"),
        ("go2trot", False, "mujoco"),
    ],
)
def test_setup_preserves_jump_training_settings_and_checkpoint_path(
    monkeypatch, task, original, backend
):
    env_cfg = SimpleNamespace(
        env=SimpleNamespace(num_envs=4096, episode_length_s=7),
        init_state=SimpleNamespace(reset_mode="training_reset"),
        commands=SimpleNamespace(resampling_time=2),
        push_robots=SimpleNamespace(toggle=True),
        viewer=SimpleNamespace(show_ui=False),
    )
    train_cfg = SimpleNamespace(
        runner=SimpleNamespace(), logging=SimpleNamespace(enable_local_saving=True)
    )
    calls = []

    def get_cfgs(name, **kwargs):
        calls.append((name, kwargs))
        return env_cfg, train_cfg

    runner = SimpleNamespace(switch_to_eval=lambda: calls.append("eval"))
    monkeypatch.setattr(play.task_registry, "get_cfgs", get_cfgs)
    monkeypatch.setattr(
        play.task_registry, "convert_frequencies_to_params", lambda *a: None
    )
    monkeypatch.setattr(play.task_registry, "set_log_dir_name", lambda *a: None)
    monkeypatch.setattr(play.task_registry, "make_env", lambda *a, **kw: env_cfg)
    monkeypatch.setattr(play.task_registry, "make_alg_runner", lambda *a: runner)
    monkeypatch.setattr(play, "set_seed", lambda *a: None)
    argv = ["--task", task, "--load_run", "saved-run", "--checkpoint", "42"]
    if backend == "vsim":
        argv.extend(["--backend", "vsim", "--device", "cuda:0"])
    if original:
        argv.append("--original_cfg")
    play.setup(play.get_play_args(argv))
    assert calls[0][1]["original_cfg"] == original
    assert calls[0][1]["load_run"] == "saved-run"
    assert train_cfg.runner.resume
    assert train_cfg.runner.checkpoint == 42
    assert calls[-1] == "eval"
    assert not env_cfg.push_robots.toggle
    if task != "go2trot":
        assert env_cfg.env.num_envs == 1
        assert env_cfg.env.episode_length_s == 7
        assert env_cfg.init_state.reset_mode == "training_reset"
        assert env_cfg.commands.resampling_time == 2
    else:
        assert env_cfg.env.episode_length_s == 50
        assert env_cfg.init_state.reset_mode == "reset_to_basic"
        assert env_cfg.commands.resampling_time == 9999


def test_headless_loop_drains_before_inference_and_never_auto_triggers():
    env = Jump()
    ui = MujocoJumpKeyboardInterface(env, attach_viewer=False)
    observations = []
    runner = SimpleNamespace(
        actor_cfg={"actions": [], "disable_actions": []},
        get_inference_actions=lambda: observations.append(bool(env.active[0])),
        set_actions=lambda *a: None,
    )
    env.step = lambda: None
    env.check_exit = lambda: None
    play.play_jump(env, runner, ui, headless=True)
    assert observations == [False] * 10
    ui._on_key(299)
    play.play_jump(env, runner, ui, headless=True)
    assert observations[10:] == [True] * 10
    assert env.accepted == 1


def test_viewer_close_exits_without_another_inference():
    env = Jump()
    env._backend._viewer = SimpleNamespace(is_running=lambda: False)
    ui = MujocoJumpKeyboardInterface(env)
    play.play_jump(env, None, ui)


def test_vsim_render_hook_uses_edges_and_preserves_jump_lifecycle():
    env = DeployJump()
    backend = env._backend
    hooks = []
    backend.add_render_hook = hooks.append
    backend.escape_key = "Escape"
    env.device = "cuda:0"
    ui = VsimJumpKeyboardInterface(env)
    held = set()
    render = SimpleNamespace(is_key_down=held.__contains__)

    def frame(*keys):
        held.clear()
        held.update(keys)
        hooks[0](render)
        ui.drain()

    frame("I")
    assert env.accepted == 0
    frame("L", "R")
    frame("L", "R")
    assert ui.pending_height == 0.57
    assert env.jump_armed.all() and env.time_since_trigger.item() == -1
    frame("I")
    assert env.accepted == 1 and env.goal_height.item() == pytest.approx(0.57)
    frame("I")
    assert env.accepted == 1
    frame("R", "J", "Escape")
    assert env.time_since_trigger.item() == -1 and ui.pending_height == 0.55
    assert env.exit
    backend.window_closed = True
    play.play_jump(env, None, ui, backend="vsim")
    closed = []
    backend.close = lambda: closed.append(True)
    play.close_jump_playback(env, "vsim")
    assert closed == [True]
