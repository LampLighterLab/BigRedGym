"""Optional task counters use iteration snapshots, not episodic reward averages."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
import wandb

from gym.envs.base.base_task import BaseTask
from learning.runners import on_policy_runner
from learning.runners.on_policy_runner import OnPolicyRunner
from learning.utils import Logger


class MetricTask(BaseTask):
    training_metric_names = (
        "metric_ready_progress_units",
        "metric_ready_completions",
        "metric_stable_samples",
        "metric_accepted_triggers",
        "metric_finished_episodes",
        "metric_readiness_deadlines",
    )

    @property
    def metric_ready_progress_units(self):
        self.metric_reads += 1
        return self.ready_progress_units


def make_runner(task_class, log_dir=None):
    # Bypass physics and model construction while keeping the real base contract.
    env = task_class.__new__(task_class)
    env.num_envs = 4
    env.dt = 0.02
    if task_class is MetricTask:
        env.metric_reads = 0
        env.ready_progress_units = torch.tensor(1234.5)
        for index, name in enumerate(task_class.training_metric_names[1:], start=1):
            setattr(env, name, torch.tensor(1000 + index))

    runner = OnPolicyRunner.__new__(OnPolicyRunner)
    runner.env = env
    runner.cfg = {"max_iterations": 2}
    runner.critic_cfg = {
        "reward": {"weights": {"shaping": 1.0}, "termination_weight": {"done": -1.0}}
    }
    runner.device = "cpu"
    runner.log_dir = log_dir
    runner.alg = SimpleNamespace(
        actor=SimpleNamespace(action_std=0.5, entropy=1.0),
        critic=SimpleNamespace(),
        mean_value_loss=0.1,
        mean_surrogate_loss=0.2,
        learning_rate=0.001,
    )
    return runner


def test_base_task_defaults_to_no_training_metrics():
    assert BaseTask.training_metric_names == ()
    assert BaseTask.__new__(BaseTask).training_metric_names == ()


@pytest.mark.parametrize("task_class", [BaseTask, MetricTask])
def test_runner_registers_task_category_only_when_opted_in(monkeypatch, task_class):
    logger = Mock()
    monkeypatch.setattr(on_policy_runner, "logger", logger)
    runner = make_runner(task_class)

    runner.set_up_logger(dt=0.04)

    logger.initialize.assert_called_once_with(4, 0.04, 2, "cpu", log_dir=None)
    categories = [call.args[0] for call in logger.register_category.call_args_list]
    assert categories == ["algorithm", "actor"] + (
        ["task"] if task_class is MetricTask else []
    )
    if task_class is MetricTask:
        logger.register_category.assert_any_call(
            "task", runner.env, list(MetricTask.training_metric_names)
        )
        assert runner.env.metric_reads == 0
    assert logger.register_rewards.call_args_list == [
        call(["shaping"]),
        call(["done"]),
        call(["total_rewards"]),
    ]
    logger.attach_torch_obj_to_wandb.assert_called_once_with(
        (runner.alg.actor, runner.alg.critic)
    )


def test_task_counts_are_iteration_snapshots_in_vitals(monkeypatch, tmp_path):
    logger = Logger()
    monkeypatch.setattr(on_policy_runner, "logger", logger)
    monkeypatch.setattr(wandb, "run", None)
    runner = make_runner(MetricTask, log_dir=str(tmp_path))
    runner.set_up_logger()
    monkeypatch.setattr(logger.timer, "get_time", lambda category: 1.0)
    assert runner.env.metric_reads == 0

    # Overflow the 100-episode reward window: task counters must remain unscaled.
    for _ in range(30):
        logger.finish_step(torch.ones(runner.env.num_envs, dtype=torch.bool))
    assert logger.reward_logs.finished_episode_count == 120
    assert runner.env.metric_reads == 0

    expected_counts = {"task/metric_ready_progress_units": 1234.5}
    expected_counts.update(
        {
            f"task/{name}": float(1000 + index)
            for index, name in enumerate(MetricTask.training_metric_names[1:], start=1)
        }
    )
    for iteration in range(1, 3):
        logger.log_all_categories()
        assert runner.env.metric_reads == iteration
        logger.finish_iteration()
        # Serialization consumes the cached scalars, not the task properties.
        assert runner.env.metric_reads == iteration
        runner.env.ready_progress_units = torch.tensor(2345.5)

    records = [
        json.loads(line)
        for line in (tmp_path / "vitals.jsonl").read_text().splitlines()
    ]
    assert [record["iteration"] for record in records] == [1, 2]
    for iteration, record in enumerate(records, start=1):
        expected_counts["task/metric_ready_progress_units"] = (
            1234.5 if iteration == 1 else 2345.5
        )
        assert {key: val for key, val in record.items() if key.startswith("task/")} == (
            expected_counts
        )
    assert (
        not set(MetricTask.training_metric_names) & logger.reward_logs.log_items.keys()
    )
