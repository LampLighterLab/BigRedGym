"""go2stand's exam envs through a real rollout: they act on the policy's
mean action, as the robot does, and never reach the PPO update."""

import pytest
import torch

from gym.utils.task_registry import task_registry
import gym.envs  # noqa: F401

N = 16


@pytest.fixture(scope="module")
def runner(tmp_path_factory):
    env_cfg, train_cfg = task_registry.get_cfgs(name="go2stand")
    env_cfg.env.num_envs = N
    train_cfg.runner.max_iterations = 1
    train_cfg.algorithm.rollout_size = N * 8  # 8 steps per env, as in training
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    train_cfg.log_dir = str(tmp_path_factory.mktemp("run"))
    env = task_registry.make_env("go2stand", env_cfg, device="cpu", headless=True)
    return task_registry.make_alg_runner(env, train_cfg)


def test_exams_act_on_the_mean_and_stay_out_of_the_update(runner, monkeypatch):
    exam = runner.env.exam_env_mask
    assert exam is not None and int(exam.sum()) == max(1, round(N * 0.125))

    sent, updated = [], []
    original_set_actions = runner.set_actions

    def record_actions(names, actions, disable=False):
        sent.append((actions.clone(), runner.alg.actor.action_mean.clone()))
        return original_set_actions(names, actions, disable)

    monkeypatch.setattr(runner, "set_actions", record_actions)
    # What PPO actually learns from, after Go2StandRunner has dropped the
    # exam envs from the rollout.
    original_update_critic = runner.alg.update_critic

    def record_update(data):
        updated.append(data.clone())
        return original_update_critic(data)

    monkeypatch.setattr(runner.alg, "update_critic", record_update)
    monkeypatch.setattr(runner, "burn_in_normalization", lambda *a, **k: None)
    runner.num_learning_iterations = 1
    runner.learn()

    assert sent and updated
    for actions, mean in sent:
        torch.testing.assert_close(actions[exam], mean[exam])
        assert (actions[~exam] != mean[~exam]).any()  # the rest explore
    data = updated[0]
    assert data.shape[1] == int((~exam).sum())
