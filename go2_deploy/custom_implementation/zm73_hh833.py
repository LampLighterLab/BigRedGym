"""In-place Go2 squat commands for the released stance-v6 actor.

The default schedule is a fixed-tempo profile at the squat rate of the song
used in the music demos (Jay Chou, "Fa Ru Xue": 116 BPM, one squat every
second beat, 0.96665 Hz), 2 cm amplitude, 18 s in total. No music plays and
no network input is needed. With GO2_RHYTHM_TRIAL set, the squats instead
follow a conductor over UDP (go2_deploy/utility/phase_stream.py), such as the
laptop that plays a song with scripts/go2rhythm/stream_song.py.
"""

import math
import os

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig
from go2_deploy.state import State
from go2_deploy.utility.phase_stream import DEFAULT_PORT, PhaseReceiver


class _RhythmSchedule:
    # Saved stance-v6 settings. FL, FR, RL, RR; hip, thigh, calf.
    default_dof_pos = 4 * [0.0, 0.9494, -1.8988]
    ctrl_freq = 50
    kp = 20.0
    kd = 0.5
    exp_moving_avg = False

    class DeployScaling:
        base_ang_vel = 0.3
        dof_pos_obs = 4 * [1.0472, 2.53075, 0.94247]
        dof_vel = 4 * [2.0, 2.0, 4.0]
        dof_pos_target = 4 * [0.2, 0.3, 0.3]

    # Fixed profile: stand 2 s, ramp in 2 s, squat 12 s, ramp out 2 s, then hold
    # the center. Re-entering custom control (stop procedure, then remote A)
    # replays it from the start.
    frequency_hz = 0.96665  # the song's 115.998 BPM grid, every second beat
    amplitude_m = 0.02
    center_offset_m = 0.0  # relative to 0.27 m
    stand_s = 2.0
    ramp_s = 2.0
    steady_s = 12.0
    advance_s = 0.0

    # Squat command source. "fixed" plays the profile above. "stream" follows
    # the newest UDP squat command on stream_port and ramps down to standing
    # when the stream stops. The limits below apply whatever the conductor sends.
    schedule_source = "fixed"
    stream_port = DEFAULT_PORT
    stream_amp_max = 0.03  # [m] start hardware music trials at 2 to 3 cm
    stream_freq_range = (0.5, 1.5)  # [Hz]
    stream_timeout_s = 0.5
    control_log_fields = (
        "rhythm_phase",
        "rhythm_frequency",
        "rhythm_amplitude",
        "rhythm_center",
        "rhythm_packet_seq",
        "rhythm_packet_age_s",
        "rhythm_stream_timed_out",
    )

    def __init__(self):
        self._receiver = None
        self.trial_id = os.environ.get("GO2_RHYTHM_TRIAL")
        if self.trial_id:
            self.schedule_source = "stream"

    def prepare_for_deployment(self):
        if self.schedule_source == "stream":
            self._stream()

    def get_log_metadata(self):
        return {
            "trial_id": self.trial_id,
            "schedule_source": self.schedule_source,
            "advance_s": self.advance_s,
            "stream_port": self.stream_port,
            "stream_amp_max_m": self.stream_amp_max,
            "stream_freq_range_hz": self.stream_freq_range,
            "stream_timeout_s": self.stream_timeout_s,
        }

    def get_custom_buffers_dict(self):
        return {
            "rhythm_start": None,
            "rhythm_previous_tick": None,
            "rhythm_phase": 0.0,
            "rhythm_amplitude": 0.0,
            "rhythm_frequency": self.frequency_hz,
            "rhythm_center": self.center_offset_m,
            "rhythm_packet_seq": None,
            "rhythm_packet_age_s": None,
            "rhythm_stream_timed_out": None,
        }

    def update_custom_buffers(self, main_controller, t):
        if main_controller._state is not State.CUSTOM_CTRL:
            for name, value in self.get_custom_buffers_dict().items():
                setattr(main_controller, name, value)
            if self._receiver is not None:
                self._receiver.reset()  # re-entering custom control ramps in again
            return
        # Recovery and e-stop can stop the loop between two custom ticks.
        previous = main_controller.rhythm_previous_tick
        if previous is None or t - previous > 0.25:
            main_controller.rhythm_start = t
            if self._receiver is not None:
                self._receiver.reset()
        main_controller.rhythm_previous_tick = t

        if self.schedule_source == "stream":
            self._update_from_stream(main_controller, t)
            return

        elapsed = t - main_controller.rhythm_start
        beat_time = max(0.0, elapsed + self.advance_s - self.stand_s)
        ramp_up = beat_time / self.ramp_s
        end = 2 * self.ramp_s + self.steady_s
        ramp_down = (end - beat_time) / self.ramp_s
        envelope = max(0.0, min(1.0, ramp_up, ramp_down))
        main_controller.rhythm_phase = (
            math.tau * self.frequency_hz * beat_time % math.tau
        )
        main_controller.rhythm_amplitude = self.amplitude_m * envelope

    def _stream(self):
        if self._receiver is None:
            self._receiver = PhaseReceiver(
                self.stream_port,
                timeout_s=self.stream_timeout_s,
                freq_range=self.stream_freq_range,
                amp_max=self.stream_amp_max,
            )
        return self._receiver

    def _update_from_stream(self, main_controller, t):
        receiver = self._stream()
        phase, freq, amp, center = receiver.update(t)
        # B′ reads the height target advance_s ahead; C uses advance_s = 0.
        main_controller.rhythm_phase = (phase + math.tau * freq * self.advance_s) % (
            math.tau
        )
        main_controller.rhythm_frequency = freq
        main_controller.rhythm_amplitude = amp
        main_controller.rhythm_center = center
        if receiver.packet is not None:
            main_controller.rhythm_packet_seq = receiver.packet["seq"]
            main_controller.rhythm_packet_age_s = max(0.0, t - receiver.t_packet)
        else:
            main_controller.rhythm_packet_seq = None
            main_controller.rhythm_packet_age_s = None
        main_controller.rhythm_stream_timed_out = receiver.timed_out(t)


class Go2RhythmDeploy(_RhythmSchedule, CustomConfig):
    task_name = "go2rhythm"
    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
        "squat_phase_obs",
        "squat_freq",
        "squat_amp",
        "squat_center_offset",
    ]
    custom_obs_sizes = {
        "squat_phase_obs": 2,
        "squat_freq": 1,
        "squat_amp": 1,
        "squat_center_offset": 1,
    }

    class DeployScaling(_RhythmSchedule.DeployScaling):
        squat_freq = 2.0
        squat_amp = 0.05
        squat_center_offset = 0.04

    def get_custom_obs_pieces(self):
        return {
            "squat_phase_obs": self._phase_obs,
            "squat_freq": self._frequency_obs,
            "squat_amp": self._amplitude_obs,
            "squat_center_offset": self._center_obs,
        }

    @staticmethod
    def _phase_obs(main_controller, lowstate_msg):
        phase = main_controller.rhythm_phase
        return torch.tensor([math.sin(phase), math.cos(phase)])

    @staticmethod
    def _frequency_obs(main_controller, lowstate_msg):
        return torch.tensor([main_controller.rhythm_frequency])

    @staticmethod
    def _amplitude_obs(main_controller, lowstate_msg):
        return torch.tensor([main_controller.rhythm_amplitude])

    @staticmethod
    def _center_obs(main_controller, lowstate_msg):
        return torch.tensor([main_controller.rhythm_center])
