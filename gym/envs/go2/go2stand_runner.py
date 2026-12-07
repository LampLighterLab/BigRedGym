"""go2stand's runner and actor: OnPolicyRunner and Actor, extended here so the
course's own files stay as they are.

Go2StandRunner registers itself in learning.runners.RUNNER_CLASSES when this
module is imported (gym/envs/go2/go2stand.py imports it), and
Go2StandRunnerCfg.runner_class_name selects it. On top of OnPolicyRunner:

* exam envs -- the env's exam_env_mask: those envs act on the policy's mean,
  as on the robot, and are left out of the PPO update; the curriculum
  promotes on them alone (Go2Stand._score_curriculum);
* the curriculum stage in every checkpoint, so a resumed run (--resume)
  continues where it was instead of re-earning every stage, and the actor's
  kick-up knows which stage it may hand over in;
* the env's log_categories in the training log (curriculum stage etc.).

Go2StandActor is the Actor with
* the last observation piece (kick_command, the deploy's clock and B flag)
  held back from the network: in training it is always zero, and the
  network is the balance controller only;
* max_noise_std, a ceiling on each action's exploration std;
* forward() = the network inside the kick-up state machine
  (gym/envs/go2/go2stand_kickup.py). forward is what
  go2_deploy.policy_bundle traces into policy.pt; training and play call
  act / act_inference, the network alone.
"""

import os

import torch

from learning.algorithms import get_algorithm_class
from learning.modules import Actor, Critic
from learning.runners import RUNNER_CLASSES
from learning.runners.on_policy_runner import OnPolicyRunner, logger

from gym.envs.go2.go2stand_kickup import build_kickup

# The deploy-only observation piece; it must come last in actor.obs.
KICK_COMMAND = "kick_command"


class Go2StandActor(Actor):
    def __init__(
        self,
        num_obs,
        num_actions,
        num_policy_obs,
        kickup=None,
        max_noise_std=None,
        **kwargs,
    ):
        super().__init__(num_policy_obs, num_actions, **kwargs)
        self.num_obs = num_obs  # what forward() and the deploy take
        self.num_policy_obs = num_policy_obs  # what the network takes
        self.max_noise_std = max_noise_std
        self.kickup = kickup

    @property
    def noise_std(self):
        """``std``, capped at max_noise_std. The entropy bonus raises the std
        of any action the reward barely depends on without limit (the
        airborne rear calves reached 6); past the cap the parameter gets no
        gradient, so it stays put."""
        if self.max_noise_std is None:
            return self.std
        return self.std.clamp(max=self.max_noise_std)

    def update_distribution(self, observations):
        mean = self.act_inference(observations)
        self.distribution = torch.distributions.Normal(
            mean, mean * 0.0 + self.noise_std
        )

    def act_inference(self, observations):
        return super().act_inference(observations[..., : self.num_policy_obs])

    def forward(self, observations):
        balance = self.act_inference(observations)
        if self.kickup is None:
            return balance
        return self.kickup(observations, balance)


class Go2StandRunner(OnPolicyRunner):
    def __init__(self, env, train_cfg, device="cpu"):
        super().__init__(env, train_cfg, device)
        exam = getattr(env, "exam_env_mask", None)
        if exam is not None:
            act, update = self.alg.act, self.alg.update

            def act_exam_on_mean(obs):
                actions = act(obs)
                return torch.where(
                    exam.unsqueeze(1), self.alg.actor.action_mean, actions
                )

            def update_without_exams(data):
                return update(data[:, ~exam])

            self.alg.act = act_exam_on_mean
            self.alg.update = update_without_exams

    def _set_up_alg(self):
        obs = list(self.actor_cfg["obs"])
        if obs[-1] != KICK_COMMAND:
            raise ValueError(f"go2stand actor.obs must end with {KICK_COMMAND!r}")
        sizes = [self.get_obs_size([name]) for name in obs]
        num_actions = self.get_action_size(self.actor_cfg["actions"])
        cfg = dict(self.actor_cfg)
        cfg.pop("smooth_exploration", None)
        actor = Go2StandActor(
            sum(sizes),
            num_actions,
            num_policy_obs=sum(sizes[:-1]),
            kickup=build_kickup(self.env, obs, sizes),
            **cfg,
        )
        critic = Critic(self.get_obs_size(self.critic_cfg["obs"]), **self.critic_cfg)
        alg_class = get_algorithm_class(self.cfg["algorithm_class_name"])
        self.alg = alg_class(actor, critic, device=self.device, **self.alg_cfg)

    def set_up_logger(self, dt=None):
        super().set_up_logger(dt)
        for category, attributes in getattr(self.env, "log_categories", {}).items():
            logger.register_category(category, self.env, attributes)

    def save(self):
        os.makedirs(self.log_dir, exist_ok=True)
        path = os.path.join(self.log_dir, "model_{}.pt".format(self.it))
        temporary = path + ".tmp"
        torch.save(
            {
                "actor_state_dict": self.alg.actor.state_dict(),
                "critic_state_dict": self.alg.critic.state_dict(),
                "optimizer_state_dict": self.alg.optimizer.state_dict(),
                "critic_optimizer_state_dict": self.alg.critic_optimizer.state_dict(),
                "iter": self.it,
                "env_state": (
                    self.env.checkpoint_state()
                    if hasattr(self.env, "checkpoint_state")
                    else {}
                ),
            },
            temporary,
        )
        os.replace(temporary, path)

    def load(self, path, load_optimizer=True):
        super().load(path, load_optimizer)
        # The hand-over stage is the config's, not the checkpoint's: runs
        # before 2026-12-06 saved the curriculum stage they had reached there.
        kickup = self.alg.actor.kickup
        if kickup is not None:
            kickup.handover_stage.fill_(int(self.env.cfg.kickup.handover_stage))
        state = torch.load(path, weights_only=True, map_location="cpu")
        self.loaded_env_state = state.get("env_state", {})
        # Only a resumed training run takes the env state; export and
        # evaluation choose their own.
        if self.cfg.get("resume") and hasattr(self.env, "load_checkpoint_state"):
            self.env.load_checkpoint_state(self.loaded_env_state)


RUNNER_CLASSES[Go2StandRunner.__name__] = Go2StandRunner
