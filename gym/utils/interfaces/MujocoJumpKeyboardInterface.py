"""Queued, single-environment Go2 jump playback controls.

Binding audit: MuJoCo 3.11.0 simulate/simulate.cc (UI definitions and
UiEvent), simulate/glfw_adapter.cc, and python/mujoco/simulate.cc:
https://github.com/google-deepmind/mujoco/tree/3.11.0
F8/F9/F10 are unbound, including with side panels enabled. Space, -/=,
brackets and F1--F7 are native shortcuts; a Python callback does not consume
them. The installed viewer.Handle.set_texts supplies the status overlay.

The callback exposes only a keycode, not release/repeat metadata. We reject
triggers while active; we do not promise one event per physical key press.
"""

from queue import Empty, Full, Queue

import torch


KEYCODE_TO_ACTION = {297: "lower", 298: "raise", 299: "trigger", 301: "rearm"}
HELP = (
    "F8/F9: pending height -/+ 0.02 m (0.45--0.65) | "
    "F12: arm/rearm (not emergency stop) | F10: jump | close: quit"
)
OUTCOMES = ("pending", "success", "fail", "deadline", "not_ready_at_trigger")


class MujocoJumpKeyboardInterface:
    """The UI thread only enqueues; all task reads/writes occur on drain()."""

    def __init__(self, env, *, attach_viewer=True, keyboard=True):
        if env.num_envs != 1 or torch.device(env.device).type != "cpu":
            raise ValueError("Go2 jump playback requires one CPU environment")
        self.env = env
        self.pending_height = 0.55
        self._pending = Queue(maxsize=128)
        self.last_trial = "none"
        self.last_input = "waiting for trigger"
        env.set_interactive_mode()
        if attach_viewer:
            if not hasattr(env._backend, "_viewer_overlay_fn"):
                raise ValueError("Go2 jump playback requires the MuJoCo CPU viewer")
            env._backend._viewer_key_callback = self._on_key if keyboard else None
            env._backend._viewer_overlay_fn = self._draw
        print(HELP)

    def _on_key(self, keycode):
        action = KEYCODE_TO_ACTION.get(keycode)
        if action is not None:
            try:
                self._pending.put_nowait(action)
            except Full:
                # Drop excess input rather than block the UI or defer an
                # unbounded backlog of triggers into future trials.
                pass

    def drain(self):
        """Apply a bounded batch before inference, never on the viewer thread."""
        for _ in range(self._pending.maxsize):
            try:
                action = self._pending.get_nowait()
            except Empty:
                break
            if action == "lower":
                previous = self.pending_height
                self.pending_height = max(0.45, round(self.pending_height - 0.02, 2))
                self.last_input = (
                    "lower height limit (0.45 m)"
                    if self.pending_height == previous
                    else f"next height {self.pending_height:.2f} m"
                )
            elif action == "raise":
                previous = self.pending_height
                self.pending_height = min(0.65, round(self.pending_height + 0.02, 2))
                self.last_input = (
                    "upper height limit (0.65 m)"
                    if self.pending_height == previous
                    else f"next height {self.pending_height:.2f} m"
                )
            elif action == "rearm":
                if getattr(self.env, "_deploy_aligned", False):
                    mask = ~self.env.timed_out & ~self.env.terminated
                    self.env.rearm(mask)
                    self.last_input = (
                        "armed (timer reset to -1)"
                        if mask.any()
                        else "rearm rejected (trial finished)"
                    )
                else:
                    self.last_input = "arm/rearm requires deploy_v1"
            else:
                # Never retain a rejected trigger for automatic later use.
                deploy_aligned = getattr(self.env, "_deploy_aligned", False)
                permission = self.env.jump_armed if deploy_aligned else self.env.ready
                mask = (
                    permission
                    & ~self.env.active
                    & ~self.env.timed_out
                    & ~self.env.terminated
                )
                heights = torch.full_like(self.env.goal_height, self.pending_height)
                accepted = self.env.trigger(mask, heights)
                self.last_input = (
                    "accepted"
                    if accepted.any()
                    else "rejected (not armed, active, or trial finished)"
                    if deploy_aligned
                    else "rejected (not ready or active)"
                )

    def reset_finished(self):
        mask = self.env.timed_out | self.env.terminated
        if mask.any():
            self.last_trial = (
                f"{OUTCOMES[int(self.env.outcome[0])]} "
                f"goal={float(self.env.goal_height[0, 0]):.2f} m "
                f"peak={float(self.env.peak_height[0]):.2f} m"
            )
            # Pending height belongs to this interface, not task reset state.
            self.env._reset_idx(mask)

    def status_text(self):
        env = self.env
        armed = (
            str(bool(env.jump_armed[0]))
            if getattr(env, "_deploy_aligned", False)
            else "n/a (legacy)"
        )
        return (
            f"{HELP}\n"
            f"Pending: {self.pending_height:.2f} m | "
            f"Latched goal: {float(env.goal_height[0, 0]):.2f} m\n"
            f"Ready: {bool(env.ready[0])} | Active: {bool(env.active[0])} | "
            f"Outcome: {OUTCOMES[int(env.outcome[0])]} | Armed: {armed}\n"
            f"Time: {float(env.time_since_trigger[0]):.2f} s | "
            f"Peak: {float(env.peak_height[0]):.2f} m\n"
            f"Input: {self.last_input} | Last trial: {self.last_trial}"
        )

    def _draw(self, viewer):
        viewer.set_texts((None, None, self.status_text(), ""))
