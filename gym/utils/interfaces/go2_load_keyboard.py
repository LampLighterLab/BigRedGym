"""MuJoCo viewer commands for the Go2 load-tracking tasks."""

import math
from queue import Empty, SimpleQueue

from gym.envs.go2.gait_phase_controller import GAIT_OFFSETS


class Go2LoadKeyboard:
    # Axis index and increment in m/s (xy) or rad/s (yaw).
    velocity_keys = {
        ord("I"): (0, 0.05), ord("K"): (0, -0.05),
        ord("J"): (1, 0.05), ord("L"): (1, -0.05),
        ord("N"): (2, 0.10), ord("M"): (2, -0.10),
    }
    load_keys = {ord("-"): -0.02, ord("="): 0.02}
    phase_keys = {ord(","): -5, ord("."): 5}
    cadence_keys = {ord("["): -0.1, ord("]"): 0.1}
    legs = ("FL", "FR", "RL", "RR")

    def __init__(self, env):
        self.env = env
        self.selection = None
        self.pending = SimpleQueue()
        env._backend._viewer_key_callback = self.pending.put
        print(
            "Go2 controls: I/K forward/back, J/L strafe, N/M yaw, 0 stop, R reset\n"
            "[/] cadence ±0.1 Hz, 1–4 select FL/FR/RL/RR, 5 select all\n"
            "-/= peak load ±0.02 body weights, ,/. phase offset ±5°, G restore walk offsets"
        )

    def apply_pending(self):
        # The viewer delivers events on its own thread. Apply them between sim steps.
        while True:
            try:
                key = self.pending.get_nowait()
            except Empty:
                return
            self._apply(key)

    def _apply(self, key):
        if ord("1") <= key <= ord("5"):
            leg = key - ord("1")
            self.selection = leg if leg < 4 else None
            print("Selected:", self.legs[leg] if leg < 4 else "all legs")
            return
        if key == ord("R"):
            self.env.reset()
            return
        if key not in (
            self.velocity_keys.keys() | self.cadence_keys.keys() |
            self.load_keys.keys() | self.phase_keys.keys() | {ord("0"), ord("G")}
        ):
            return

        env = self.env
        controller = env.gait_phase_controller
        velocity = env.commands[0].tolist()
        offsets = controller.offsets[0].tolist()
        peaks = env.peak_force_command[0].tolist()
        cadence = controller.desired_frequency[0, 0].item()
        legs = range(4) if self.selection is None else (self.selection,)

        if key in self.velocity_keys:
            axis, increment = self.velocity_keys[key]
            ranges = env.command_ranges
            bounds = (ranges["lin_vel_x"], (-ranges["lin_vel_y"], ranges["lin_vel_y"]),
                      (-ranges["yaw_vel"], ranges["yaw_vel"]))
            velocity[axis] = max(bounds[axis][0], min(bounds[axis][1], velocity[axis] + increment))
        elif key == ord("0"):
            velocity = [0.0, 0.0, 0.0]
        elif key in self.cadence_keys:
            low, high = env.cfg.load_training.cadence_range_hz
            cadence = max(low, min(high, round(cadence + self.cadence_keys[key], 2)))
        elif key in self.load_keys:
            low, high = env.cfg.peak_force_training.range
            for leg in legs:
                peaks[leg] = max(low, min(high, peaks[leg] + self.load_keys[key]))
        elif key in self.phase_keys:
            for leg in legs:
                offsets[leg] += math.radians(self.phase_keys[key])
        else:
            offsets = GAIT_OFFSETS["walk"]

        # Controller state lives in float32 tensors, including values at the limits.
        env.set_motion_commands(velocity, offsets, peaks, cadence_hz=round(cadence, 5))
        print(
            f"Velocity {tuple(round(v, 2) for v in velocity)} · {cadence:.2f} Hz · "
            f"peaks {tuple(round(p, 2) for p in peaks)} · "
            f"offsets {tuple(round(math.degrees(p)) % 360 for p in offsets)}°"
        )
