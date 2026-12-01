from gym.envs.go2.go2 import TargetClipAndLatencyMixin
from gym.envs.go2.go2trot import Go2Trot


class Go2TrotSym(TargetClipAndLatencyMixin, Go2Trot):
    """Go2Trot with dof_pos_target clipping and action latency (go2trotsym)."""
