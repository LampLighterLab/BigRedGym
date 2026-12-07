"""Proprioceptive features and runtime history for Phase 2 velocity estimates."""

from collections import deque

import torch


HISTORY_STEPS = 8


def velocity_features(joint_offset, joint_velocity, body_gyro, projected_gravity):
    """Build one sample using canonical joints and body-frame IMU quantities."""
    return torch.cat(
        (joint_offset, joint_velocity, body_gyro, projected_gravity), dim=-1
    )


class ProprioVelocity:
    """Run a saved simulation-trained estimator using only proprioception."""

    def __init__(self, path):
        self.model = torch.jit.load(str(path), map_location="cpu").eval()
        self.samples = deque(maxlen=HISTORY_STEPS)

    def update(self, features):
        self.samples.append(features.clone())
        if len(self.samples) < HISTORY_STEPS:
            return features.new_zeros(2)
        prediction = self.model(torch.stack(tuple(self.samples)))
        if prediction.shape != (2,) or not torch.isfinite(prediction).all():
            raise ValueError("Velocity estimator returned an invalid planar velocity")
        return prediction
