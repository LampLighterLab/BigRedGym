"""Dedicated Warp candidate worlds; never step or reset the borrowed evaluator."""

import copy
import random

import numpy as np
import torch

from learning.intervention.dynamics.interface import PredictionBatch, RolloutModel
from learning.intervention.helpers.observations import Go2TrotAdapter


class WarpRolloutModel(RolloutModel):
    def __init__(self, adapter, policy_binding, q_binding, *, count):
        from gym.utils.task_registry import task_registry
        import warp as wp

        if count < 1:
            raise ValueError("prediction world count must be positive")
        self.count = count
        self.device = torch.device(adapter.env.device)
        self.wp = wp
        cfg = copy.deepcopy(adapter.env.cfg)
        cfg.env.num_envs = count
        # Construction samples startup/reset randomness; do not consume evaluator RNG.
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[self.device]):
                self.env = task_registry.make_env(
                    "go2trot", cfg, device=str(self.device), headless=True
                )
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
        configured = False
        try:
            self._configure(adapter, policy_binding, q_binding)
            configured = True
        finally:
            if not configured:
                self.close()

    def _configure(self, adapter, policy_binding, q_binding):
        self.adapter = Go2TrotAdapter(self.env)
        from learning.intervention.dynamics.metadata import describe
        from learning.intervention.helpers.specs import validate_prediction_builder

        self.spec, self.identity = describe(
            adapter, framework="torch", adapter_id="go2trot-warp-v1"
        )
        for binding in (policy_binding, q_binding):
            validate_prediction_builder(
                self.spec,
                adapter.builder(binding, "torch"),
                batch_size=self.count,
                require_forward_derivatives=False,
            )
        self.policy_names = policy_binding.obs_names
        self.q_names = q_binding.obs_names
        if self.adapter.binding(self.policy_names) != policy_binding:
            raise ValueError("prediction policy binding differs from evaluator")
        if self.adapter.binding(self.q_names) != q_binding:
            raise ValueError("prediction Q binding differs from evaluator")
        # Counterfactual commands/disturbances are held, not sampled from the future.
        self.env._resample_commands = lambda _: None
        self.env._push_robots = lambda: None
        self.started = False

    def begin(self, state, count):
        if count != self.count or state.native.env_ids.numel() != 1:
            raise ValueError(
                "Warp rollout branches one evaluator into its fixed K worlds"
            )
        backend = self.env._backend
        for name, value in state.native.integration.items():
            target = self.wp.to_torch(getattr(backend._d, name))
            target.copy_(value.expand_as(target))
        for name, value in state.native.model_parameters.items():
            target = self.wp.to_torch(getattr(backend._m, name))
            target.copy_(value.expand_as(target))
        for name, value in state.task.items():
            if name == "torque_limits":
                # Immutable limits, checked through matching construction.
                continue
            target = getattr(self.env, name)
            target.copy_(value.expand_as(target))
        backend._sync_assembled_states()
        mask = torch.ones(self.count, dtype=torch.bool, device=self.device)
        self.env._refresh_base_observations(mask)
        self.env.dof_pos_obs[:] = self.env.dof_pos - self.env.default_dof_pos
        self.env._update_phase_observation()
        self.env._update_gait_reference()
        self.env._reset_buffers()
        self.started = True

    def step(self, actions):
        if not self.started:
            raise RuntimeError("begin prediction before stepping")
        if actions.shape != (self.count, self.env.num_actuators):
            raise ValueError("prediction actions must be [K,A]")
        if actions.device != self.device or actions.dtype != torch.float32:
            raise ValueError("prediction actions must match CUDA/float32 model")
        self.env.dof_pos_target.copy_(actions * self.env.scales["dof_pos_target"])
        self.env.step()
        return PredictionBatch(
            self.env.get_states(self.policy_names),
            self.env.get_states(self.q_names),
            self.env.terminated.clone(),
            self.env.timed_out.clone(),
        )

    def close(self):
        self.env._backend.close()
        self.started = False
