"""The kick-up interface: four-leg stance -> handstand, inside our controller.

No kick-up exists yet (trajectory optimization, or a teammate's branch, to
come). Go2StandController only needs this shape from it:

    kickup.start(q_abs)   -- called once, with the measured joint angles
    kickup.target(t)      -- absolute PD target, canonical joint order,
                             t seconds after start
    kickup.done(t)        -- True once the robot is in the balance policy's
                             training distribution; the controller hands over
                             on that tick, with no state switch and no gap in
                             commands

With ``kickup=None`` the B button is refused with a message.
"""

from typing import Protocol

import torch


class Kickup(Protocol):
    def start(self, q_abs: torch.Tensor) -> None: ...

    def target(self, t: float) -> torch.Tensor: ...

    def done(self, t: float) -> bool: ...
