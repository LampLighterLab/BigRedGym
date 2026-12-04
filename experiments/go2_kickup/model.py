"""The Go2 exactly as the go2stand simulator builds it, and its planar twin."""

from types import SimpleNamespace

from gym import GYM_ROOT_DIR
from gym.envs.base.mujoco_cpu_backend import MuJocoCPUBackend
from gym.envs.base.urdf_limits import parse_urdf_limits
from gym.envs.go2.go2stand_config import Go2StandCfg
from gym.utils.helpers import class_to_dict

from experiments.go2_kickup.planar import PlanarGo2, extract_params


def _namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _namespace(v) for k, v in value.items()})
    return value


def build_mujoco(sim_dt=None, visual=False):
    """The go2stand MuJoCo model: same URDF, armature, damping, contact
    settings and physics step as training (480 Hz unless ``sim_dt``).
    ``visual`` keeps the visual meshes, for rendering."""
    cfg = _namespace(class_to_dict(Go2StandCfg()))
    cfg.sim_dt = (
        sim_dt if sim_dt is not None else 1.0 / cfg.control.desired_sim_frequency
    )
    backend = MuJocoCPUBackend()
    model = backend._load_model(cfg, discard_visual=not visual)
    backend._configure_model(model, cfg, "cpu")
    return model


def urdf_limits():
    """Per-joint (effort, speed) from the URDF, keyed by joint name."""
    limits = parse_urdf_limits(Go2StandCfg.asset.file.format(GYM_ROOT_DIR=GYM_ROOT_DIR))
    effort = {name: v[0] for name, v in limits.items()}
    speed = {name: v[1] for name, v in limits.items()}
    return effort, speed


def load(sim_dt=None):
    """(MuJoCo model, lumped planar parameters, symbolic planar model)."""
    model = build_mujoco(sim_dt)
    effort, speed = urdf_limits()
    params = extract_params(model, effort, speed)
    return model, params, PlanarGo2(params)
