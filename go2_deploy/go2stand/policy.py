"""Load a trained go2stand actor, plus a one-robot env for its constants
(joint limits, rated speeds, scales, handstand attitude) -- read off the
same objects training used, so the deploy cannot disagree with them."""

from gym.utils.task_registry import task_registry
from gym.utils.helpers import set_seed
import gym.envs  # noqa: F401  (registers the tasks)


def load_policy(load_run=None, checkpoint=-1):
    env_cfg, train_cfg = task_registry.get_cfgs(name="go2stand")
    env_cfg.env.num_envs = 1
    env_cfg.seed = 0
    train_cfg.seed = 0
    # The env exists only for its constants; no randomized errors in them.
    env_cfg.sim2real.enabled = False

    train_cfg.runner.device = "cpu"
    train_cfg.runner.resume = True
    train_cfg.runner.load_run = load_run if load_run is not None else -1
    train_cfg.runner.checkpoint = checkpoint
    train_cfg.logging.enable_local_saving = False

    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    task_registry.set_log_dir_name(train_cfg)
    set_seed(env_cfg.seed)
    env = task_registry.make_env(
        name="go2stand", env_cfg=env_cfg, device="cpu", headless=True
    )
    runner = task_registry.make_alg_runner(env, train_cfg)
    runner.switch_to_eval()  # make_alg_runner printed which checkpoint
    # The curriculum stage the run reached, so env.curriculum_stage_max says
    # which start states the policy has practised catching (the kick-up's
    # hand-over test). Checkpoints from before it was saved read as stage 0.
    env.load_checkpoint_state(getattr(runner, "loaded_env_state", {}) or {})
    return runner.alg.actor, env
