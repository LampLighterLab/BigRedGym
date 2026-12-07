"""Queue swing target adjustments from the MuJoCo viewer."""

from queue import Empty, SimpleQueue


SWING_KEYCODES = frozenset(b"[]KI")


class MujocoSwingKeyboardInterface:
    def __init__(self, env):
        self.env = env
        self.keys = SimpleQueue()
        self.height_limits = env.cfg.swing.height_range_m
        self.length_limits = env.swing_length_limits
        self.height = env.manual_swing_height
        if self.height is None:
            self.height = sum(self.height_limits) / 2
        self.length = env.manual_swing_length
        if self.length is None:
            self.length = sum(self.length_limits) / 2
        self._set_targets()

        self.previous_callback = env._backend._viewer_key_callback
        env._backend._viewer_key_callback = self._on_key
        print(
            "Swing keys (all feet): [ / ] height −/+0.5 cm; K / I length −/+1 cm",
            flush=True,
        )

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
        if key in b"[]":
            lower, upper = self.height_limits
            change = 0.005 if key == ord("]") else -0.005
            self.height = min(upper, max(lower, self.height + change))
        else:
            lower, upper = self.length_limits
            change = 0.01 if key == ord("I") else -0.01
            self.length = min(upper, max(lower, self.length + change))
        self._set_targets()
        print(
            f"Next shared swing targets: height {100 * self.height:.1f} cm, "
            f"length {100 * self.length:.1f} cm",
            flush=True,
        )

    def _set_targets(self):
        self.env.set_swing_amplitudes(height=self.height, length=self.length)
