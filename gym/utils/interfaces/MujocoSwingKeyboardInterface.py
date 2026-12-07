"""Queue swing target adjustments from the MuJoCo viewer."""

from queue import Empty, SimpleQueue


SWING_KEYCODES = frozenset(b"12345[]KI")


class MujocoSwingKeyboardInterface:
    def __init__(self, env):
        self.env = env
        self.keys = SimpleQueue()
        self.legs = ("FL", "FR", "RL", "RR")
        self.selection = slice(None)
        self.height_limits = env.cfg.swing.height_range_m
        self.length_limits = env.swing_length_limits
        self.heights = self._initial_targets(
            env.manual_swing_height, self.height_limits
        )
        self.lengths = self._initial_targets(
            env.manual_swing_length, self.length_limits
        )
        self._set_targets()

        self.previous_callback = env._backend._viewer_key_callback
        env._backend._viewer_key_callback = self._on_key
        print(
            "Swing keys: [ / ] height −/+0.5 cm; K / I length −/+1 cm; "
            "1 all feet, 2 FL, 3 FR, 4 RL, 5 RR",
            flush=True,
        )

    def _initial_targets(self, manual, limits):
        if manual is not None:
            return manual.clone()
        return self.env.phase.new_full((4,), sum(limits) / 2)

    def _on_key(self, keycode):
        if keycode in SWING_KEYCODES:
            self.keys.put(keycode)
        elif self.previous_callback is not None:
            self.previous_callback(keycode)

    def apply_pending(self):
        # The viewer posts key events from another thread. Apply them on the
        # simulation thread before the next policy action.
        while True:
            try:
                key = self.keys.get_nowait()
            except Empty:
                return
            self._apply_key(key)

    def _apply_key(self, key):
        if ord("1") <= key <= ord("5"):
            if key == ord("1"):
                self.selection = slice(None)
                name = "all feet"
            else:
                self.selection = key - ord("2")
                name = self.legs[self.selection]
            print(f"Swing selection: {name}", flush=True)
            return

        if key in b"[]":
            targets = self.heights
            limits = self.height_limits
            change = 0.005 if key == ord("]") else -0.005
        else:
            targets = self.lengths
            limits = self.length_limits
            change = 0.01 if key == ord("I") else -0.01
        targets[self.selection] = (targets[self.selection] + change).clamp(*limits)
        self._set_targets()
        heights = ", ".join(f"{value * 100:.1f}" for value in self.heights.tolist())
        lengths = ", ".join(f"{value * 100:.1f}" for value in self.lengths.tolist())
        print(
            f"Next swing targets (FL, FR, RL, RR): height [{heights}] cm, "
            f"length [{lengths}] cm",
            flush=True,
        )

    def _set_targets(self):
        self.env.set_swing_amplitudes(heights=self.heights, lengths=self.lengths)
