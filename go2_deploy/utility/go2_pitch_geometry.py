"""Kinematic measurements for the deployed Go2 pitch-feedback law."""

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from gym.utils.go2_pitch_feedback import JOINT_BODIES, pitch_feedback_targets


def load_go2_geometry(path):
    urdf = ET.parse(path).getroot()
    for link in urdf.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    spec = mujoco.MjSpec.from_string(ET.tostring(urdf, encoding="unicode"))
    spec.compiler.fusestatic = False
    spec.compiler.balanceinertia = True
    return spec.compile()


class Go2PitchGeometry:
    """Use only joint encoders, IMU and foot-force measurements at runtime."""

    def __init__(self, model, joints):
        self.model = model
        self.data = mujoco.MjData(model)
        self.qpos = [int(model.joint(name).qposadr[0]) for name in joints]
        self.feet = [model.body(f"{leg}_foot").id for leg in ("FL", "FR", "RL", "RR")]
        self.hinges = [model.body(name).id for name in JOINT_BODIES]
        self.actuators = [joints.index(f"{name}_joint") for name in JOINT_BODIES]
        head = [model.body(name).id for name in ("Head_upper", "Head_lower")]
        self.head_geoms = np.flatnonzero(np.isin(model.geom_bodyid, head))
        self.head_radius = model.geom_rbound[self.head_geoms].copy()
        self.weight = float(model.body_mass.sum()) * 9.81
        self.local_axis = torch.tensor([[0.0, 1.0, 0.0]])

    def correction(self, settings, dt, blend, gravity, gyro, position, foot_force):
        if blend == 0 and float(gravity[0]) <= math.cos(
            math.radians(settings["start_deg"])
        ):
            return position.new_zeros(4), 0.0
        # Run FK with the torso as the reference frame. World-up from the IMU
        # gives the heights relative to the two supporting front-foot centers.
        self.data.qpos[self.qpos] = position.numpy()
        mujoco.mj_kinematics(self.model, self.data)
        feet = torch.as_tensor(self.data.xpos[self.feet], dtype=torch.float32)
        hinge_pos = torch.as_tensor(
            self.data.xpos[self.hinges], dtype=torch.float32
        ).reshape(2, 2, 3)
        hinge_axis = torch.as_tensor(
            self.data.xmat[self.hinges].reshape(2, 2, 3, 3)[..., 1].copy(),
            dtype=torch.float32,
        )
        up = -gravity
        heights = feet @ up
        front_height = heights[:2].mean()
        # A conservative geometric proxy for head contact on level ground.
        head = self.data.geom_xpos[self.head_geoms] @ up.numpy() - self.head_radius
        head_near_floor = head.min() <= float(front_height) - 0.022 + 0.01

        correction, new_blend = pitch_feedback_targets(
            settings,
            dt,
            torch.tensor([blend]),
            gravity[None],
            gyro[1:2],
            foot_force[None] / self.weight,
            (heights[2:] - front_height)[None],
            torch.tensor([head_near_floor]),
            feet[None, :2],
            feet[:2][None, :, None, :] - hinge_pos[None],
            self.local_axis,
            hinge_axis[None],
        )
        return correction[0], float(new_blend[0])
