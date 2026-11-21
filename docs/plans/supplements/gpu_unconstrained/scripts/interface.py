"""Minimal replaceable interface sketch for the soft-penalty controller.

The point of the sketch is the separation the common controller API needs:

  * an objective that returns a scalar loss and *supplied* action gradients
    (forward-mode, evaluated on device), with no bounds, clipping or trust
    region of its own;
  * an optimiser configuration plus per-environment optimiser state that only
    decides how a gradient becomes an action update;
  * a controller that owns artifact loading, the device-resident state
    conversion, action selection, resets and diagnostics.

Swapping Adam for plain gradient descent changes only ``SolverSpec.kind``.  It
cannot change the penalties, the state convention, or introduce an action bound,
because none of those live in the solver.

This file is documentation: it is not imported by the experiment scripts, and
``build``/``action``/``reset``/``close`` are deliberately thin wrappers around
``uncon.Controller``.
"""

from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp

import q2cbf as C
import uncon as U


class ObjectiveSpec(NamedTuple):
    """Everything that defines L; shared by every solver."""

    theta: float          # return threshold in Q units
    beta: float           # intervention parameter, 0 < beta <= 1
    m_b: float            # weight on P_tau(b)
    m_c: float            # weight on P_tau(c)
    tau: float            # softplus smoothing, Q units
    horizon: str = "one_control_interval"  # F contract; fixed by the task


class SolverSpec(NamedTuple):
    kind: str             # "adam" | "sgd"
    lr: float
    updates: int          # fixed budget, no line search
    warm_start: bool = False  # baseline is False: moments reset per decision


class ControllerApi(Protocol):
    def build(self, artifacts, model_path: str, objective: ObjectiveSpec,
              solver: SolverSpec) -> None: ...

    def action(self, state) -> jax.Array: ...

    def reset(self, mask) -> None: ...

    def close(self) -> None: ...


class SoftPenaltyController:
    """build / action / reset / close around ``uncon.Controller``."""

    def __init__(self):
        self._ctl = None

    # --- construction -----------------------------------------------------
    def build(self, artifacts, model_path, objective: ObjectiveSpec,
              solver: SolverSpec):
        cfg = {
            "theta": objective.theta,
            "beta": objective.beta,
            "m_b": objective.m_b,
            "m_c": objective.m_c,
            "tau": objective.tau,
        }
        self._ctl = U.build(
            model_path,
            artifacts,
            cfg,
            kind=solver.kind,
            lr=solver.lr,
            updates=solver.updates,
            diagnostics="final",
        )
        return self

    # --- one decision -----------------------------------------------------
    def action(self, state):
        """``state`` is the augmented state already on the device.

        Returns the selected action on the device.  Diagnostics are produced by
        ``diagnostics()`` from the same decision and are device-resident.
        """
        a, self._last = self._ctl.decide(state)
        return a

    def diagnostics(self):
        """Device-resident scalars: b, c, h_next, loss, move, saturation."""
        return self._last

    # --- lifecycle --------------------------------------------------------
    def reset(self, mask=None):
        """Nothing persistent to reset: moments are re-initialised per decision.

        A cross-decision warm start would keep the optimiser state here, keyed
        by environment, and would be a separately labelled experiment.
        """
        return None

    def close(self):
        self._ctl = None


def objective_value_and_grad(obj, x, a, a0):
    """The supplied-gradient entry point every solver must use.

    ``uncon.value_and_jacfwd`` returns the primal value and the full 12-D action
    gradient from one forward-mode linearisation; the MJX physics solver is
    never differentiated in reverse mode.
    """
    return U.value_and_jacfwd(lambda aa: obj.loss(x, aa, a0), a)


# The action the interface hands back has no bounds applied.  The environment's
# own torque clip still applies inside the physics step; a controller that
# clipped here would no longer be optimising the agreed objective.
assert not hasattr(U.Controller, "clip"), "no action bounds by design"


def _unused():  # keeps the import of C meaningful in the sketch
    return jnp.zeros(1), C.CTRL_DT
