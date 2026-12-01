"""Go2 training task for an actor that follows variable oscillator references."""

import math

import torch

from gym.envs.go2.go2_oscillators import desired_force, phase_rate
from gym.envs.go2.go2osc import Go2Osc
from gym.envs.go2.go2osc_config import Go2OscCfg, Go2OscRunnerCfg
from gym.utils.sampling import masked_update


class Go2OscPhase2(Go2Osc):
    def _init_buffers(self):
        super()._init_buffers()
        self.osc_rate = torch.full_like(self.phase, self.cfg.osc.omega)
        self.osc_peak = torch.full_like(self.phase, self.cfg.osc.amplitude)
        self.osc_feedback = torch.zeros_like(self.phase[:, :1])

    def _oscillator_rate(self, measured_grf):
        return phase_rate(
            self.phase,
            measured_grf.clamp(max=1),
            self.osc_rate,
            self.osc_feedback,
            self.cfg.osc.xi,
        ) / (2 * math.pi)

    def _advance_oscillators(self):
        dt = self.dt / self.cfg.control.decimation
        rate = self._oscillator_rate(self._vertical_grndforce())
        self.phase = (self.phase + 2 * math.pi * rate * dt).remainder(2 * math.pi)

    def _update_oscillator_observations(self):
        self.measured_grf = self._vertical_grndforce()
        self.target_grf = desired_force(self.phase, self.osc_peak)
        self.phase_obs = torch.cat((self.phase.sin(), self.phase.cos()), dim=1)
        self.phase_frequency = self._oscillator_rate(self.measured_grf)

    def _reset_oscillator_profiles(self, reset_mask):
        rates = self.cfg.osc.omega + 0.1 * (2 * torch.rand_like(self.phase) - 1)
        peaks = self.cfg.osc.amplitude * (0.95 + 0.10 * torch.rand_like(self.phase))
        feedback = self.cfg.osc.sigma * (torch.rand_like(self.osc_feedback) < 0.5)
        masked_update(self.osc_rate, rates, reset_mask)
        masked_update(self.osc_peak, peaks, reset_mask)
        masked_update(self.osc_feedback, feedback, reset_mask)


class Go2OscPhase2Cfg(Go2OscCfg):
    class commands(Go2OscCfg.commands):
        class ranges(Go2OscCfg.commands.ranges):
            lin_vel_x = [0.3, 0.45]


class Go2OscPhase2RunnerCfg(Go2OscRunnerCfg):
    class actor(Go2OscRunnerCfg.actor):
        obs = [name for name in Go2OscRunnerCfg.actor.obs if name != "measured_grf"]

    class runner(Go2OscRunnerCfg.runner):
        experiment_name = "go2osc_phase2_from_phase1_450_seed123"
