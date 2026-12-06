"""Fixed horizontal force contract shared by training and both MPC adapters."""

# Fraction of total robot weight per foot. This is part of the trained policy
# contract, not a runtime command, randomized parameter, or MPC decision.
HORIZONTAL_PEAK_BODY_WEIGHTS = 0.05


def forward_force_target(phase, signed_rate):
    """Signed stance waveform; zero during swing or at zero phase rate."""
    return HORIZONTAL_PEAK_BODY_WEIGHTS * signed_rate.sign() * (-phase.sin()).clamp_min(0)
