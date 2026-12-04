"""The whole deploy controller on the simulated Go2: stance -> kick-up -> balance.

Go2StandController -- the object go2_deploy runs on the robot, with the
trained actor and the shipped kick-up plan -- is fed the observation the robot
would send (gyro, gravity from the IMU quaternion, joint angles and speeds,
last target; the same pieces as go2_deploy.utility.deploy_utility) at the
deploy rate, and its target and feedforward are tracked by the motor PD law
the training env uses. The script presses A (engage) at t = 0 and B once the
stance has settled, then lets the policy hold.

    .venv/bin/python -m experiments.go2_kickup.closed_loop --load_run <run> \\
        --checkpoints 1000 1250 1500 [--video out.mp4] [--balance_s 10]

Without --video it scores each checkpoint: whether it is still up, how long
it stayed in a loose handstand (within 10 deg of the trained attitude, rear
feet clear) and how far the front feet wandered.
"""

import argparse
import math

import mujoco
import numpy as np
import torch

from experiments.go2_kickup.model import build_mujoco
from experiments.go2_kickup.replay import LEGS, Errors, Joints
from experiments.go2_kickup.validate import mujoco_state
from gym.utils.torch_quat import quat_rotate_inverse

UP_TOLERANCE = math.radians(10.0)


def _actor(load_run, checkpoint):
    """The trained actor at ``checkpoint`` of logs/go2stand/<load_run>, and
    the curriculum stage that checkpoint reached."""
    from gym.utils.helpers import set_seed
    from gym.utils.task_registry import task_registry
    import gym.envs  # noqa: F401

    env_cfg, train_cfg = task_registry.get_cfgs(name="go2stand")
    env_cfg.env.num_envs = 1
    env_cfg.seed = train_cfg.seed = 0
    env_cfg.sim2real.enabled = False
    train_cfg.runner.device = "cpu"
    train_cfg.runner.resume = True
    train_cfg.runner.load_run = load_run
    train_cfg.runner.checkpoint = checkpoint
    train_cfg.logging.enable_local_saving = False
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    task_registry.set_log_dir_name(train_cfg)
    set_seed(0)
    env = task_registry.make_env(
        name="go2stand", env_cfg=env_cfg, device="cpu", headless=True
    )
    runner = task_registry.make_alg_runner(env, train_cfg)
    runner.switch_to_eval()
    state = getattr(runner, "loaded_env_state", {}) or {}
    return runner.alg.actor, state.get("curriculum_stage_max", 0)


def _controller(load_run, checkpoint):
    """The deploy's own path, as on the robot: export the policy bundle,
    load it back, and build the controller through the go2stand
    CustomConfig. Returns (cfg, controller)."""
    import tempfile

    from go2_deploy.deploy_config import DeployConfig
    from go2_deploy.policy_bundle import export_bundle, load_bundle
    from go2_deploy.rl_controller import RLController
    from go2_deploy.utility.import_custom_impl import load_custom_impl

    custom = load_custom_impl("go2stand")
    actor, stage = _actor(load_run, checkpoint)
    with tempfile.TemporaryDirectory() as bundle:
        provenance = {"run": load_run, "curriculum_stage_max": int(stage)}
        export_bundle(actor, DeployConfig(custom), bundle, provenance)
        policy, cfg = load_bundle(bundle, custom)
    return cfg, custom.make_controller(cfg, RLController(cfg, policy))


class Sim:
    def __init__(self, cfg, ctl, visual=False, errors=None):
        self.cfg, self.ctl = cfg, ctl
        self.errors = errors or Errors()
        self.model = build_mujoco(visual=visual)
        if self.errors.friction is not None:
            self.model.geom_friction[:, 0] = self.errors.friction
        offsets = self.errors.offsets
        self.offsets = np.zeros(12) if offsets is None else np.asarray(offsets)
        self.previous = None  # last command, in force during the latency
        self.data = mujoco.MjData(self.model)
        self.J = Joints(self.model)
        self.feet = [self.model.body(f"{leg}_foot").id for leg in LEGS]
        self.n_sub = round(1.0 / (cfg.ctrl_freq * self.model.opt.timestep))
        self.default = cfg.default_dof_pos.numpy()
        settings = ctl.settings
        self.last_target = torch.zeros(12)
        q0 = ctl.kickup.stance_command() if ctl.kickup is not None else None
        stance = q0.q.numpy() if q0 is not None else np.array(settings.stance_dof_pos)
        # Standing on four feet in the stance pose, as Unitree's sport mode
        # leaves it when A is pressed.
        with np.load(settings.kickup_plan) as plan:
            qpos, _, _ = mujoco_state(self.model, plan["q0"], np.zeros(7))
        self.data.qpos[:] = qpos
        self.data.qpos[self.J.qpos] = stance
        self.data.qpos[2] += 0.002
        mujoco.mj_forward(self.model, self.data)
        self.scale = {
            name: torch.as_tensor(getattr(cfg.DeployScaling, name, 1.0))
            for name in cfg.obs_vector
        }

    def obs(self):
        d = self.data
        quat_xyzw = torch.tensor(d.qpos[[4, 5, 6, 3]], dtype=torch.float)
        pieces = {
            "base_ang_vel": torch.tensor(d.qvel[3:6], dtype=torch.float),
            "projected_gravity": quat_rotate_inverse(
                quat_xyzw.unsqueeze(0), torch.tensor([[0.0, 0.0, -1.0]])
            )[0],
            "dof_pos_obs": torch.tensor(
                d.qpos[self.J.qpos] + self.offsets - self.default, dtype=torch.float
            ),
            "dof_vel": torch.tensor(d.qvel[self.J.dof], dtype=torch.float),
            "dof_pos_target": self.last_target,
        }
        return torch.cat([pieces[n] / self.scale[n] for n in self.cfg.obs_vector])

    def tick(self, on_substep=None):
        """One control period. Returns ``fallen`` (the controller's e-stop)."""
        target = self.ctl.act(self.obs())
        fallen = self.ctl.fallen
        self.last_target = target.clone()
        q_des = target.numpy() + self.default
        dq_des, ff = np.zeros(12), np.zeros(12)
        if self.ctl.feedforward is not None:
            dq_des, ff = (v.numpy() for v in self.ctl.feedforward)
        # The training env's motor model (Go2Stand._compute_torques): the
        # previous command stays in force for the latency, the motor tracks
        # its MEASURED angle, and strength scales the torque after the limit.
        e = self.errors
        kp, kd = self.cfg.kp * e.kp_scale, self.cfg.kd * e.kp_scale
        command = (q_des, dq_des, ff)
        previous = self.previous or command
        self.previous = command
        delay = round(e.latency_s / self.model.opt.timestep)
        for sub in range(self.n_sub):
            d = self.data
            q_des, dq_des, ff = previous if sub < delay else command
            q, qd = d.qpos[self.J.qpos] + self.offsets, d.qvel[self.J.dof]
            tau = kp * (q_des - q) + kd * (dq_des - qd) + ff
            tau = np.clip(tau, -self.J.effort, self.J.effort) * e.motor_strength
            d.qfrc_applied[:] = 0.0
            d.qfrc_applied[self.J.dof] = tau
            mujoco.mj_step(self.model, d)
            if on_substep is not None:
                on_substep(self)
        return fallen

    def pitch(self):
        R = self.data.xmat[1].reshape(3, 3)
        return math.atan2(R[0, 2], R[2, 2])

    def handstand_error(self):
        """Angle between the body and the trained handstand attitude."""
        p = self.ctl.kickup.stages.base_pitch
        target = np.array(
            [[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]]
        )
        R = self.data.xmat[1].reshape(3, 3)
        return math.acos(np.clip((np.trace(target.T @ R) - 1) / 2, -1, 1))

    def rear_clear(self):
        return min(self.data.xpos[f][2] for f in self.feet[2:]) > 0.10 + 0.022

    def front_mid(self):
        return np.mean([self.data.xpos[f][:2] for f in self.feet[:2]], axis=0)


def run(
    cfg,
    ctl,
    balance_s=10.0,
    settle_extra_s=0.3,
    visual=False,
    on_substep=None,
    errors=None,
):
    """A -> stance -> B -> kick-up -> balance. Returns a summary dict."""
    from go2_deploy.go2stand.controller import Phase

    sim = Sim(cfg, ctl, visual=visual, errors=errors)
    ctl.engage()
    dt = 1.0 / cfg.ctrl_freq
    out = dict(handover_t=None, handover_stage=None, fell_t=None, up_s=0.0)
    t, pressed, home = 0.0, False, None
    end = None
    while end is None or t < end:
        if (
            not pressed
            and ctl.stance_settled
            and t >= ctl.settings.stance_ramp_s + settle_extra_s
        ):
            ctl.request_kickup()
            pressed, out["b_t"] = True, t
        phase_before = ctl.phase
        fallen = sim.tick(on_substep)
        t += dt
        if phase_before == Phase.KICKUP and ctl.phase == Phase.BALANCE:
            out["handover_t"] = t - out["b_t"]
            out["handover_stage"] = ctl.kickup.stages.needed(
                sim.pitch(), sim.data.qvel[4]
            )
            end = t + balance_s
            home = sim.front_mid()
            out["wander"] = 0.0
        if ctl.phase == Phase.BALANCE:
            if sim.handstand_error() < UP_TOLERANCE and sim.rear_clear():
                out["up_s"] += dt
            out["wander"] = max(out["wander"], np.linalg.norm(sim.front_mid() - home))
        if fallen or (ctl.phase == Phase.BALANCE and sim.handstand_error() > 1.0):
            out["fell_t"] = t - (out["b_t"] + out["handover_t"])
            # keep rendering a moment so the fall is visible
            end = min(end, t + 1.0) if end is not None else t + 1.0
            if fallen:
                break
        if t > 60:
            break
    return out


def score(load_run, checkpoints, balance_s, draws=0, seed=0):
    """Nominal robot, then ``draws`` random draws of the training's
    sim-to-real errors (replay.Errors.draw) per checkpoint."""
    for ck in checkpoints:
        cfg, ctl = _controller(load_run, ck)
        r = run(cfg, ctl, balance_s)
        stage = r["handover_stage"]
        fell = "stayed up" if r["fell_t"] is None else f"FELL after {r['fell_t']:.1f} s"
        print(
            f"{load_run} @ {ck}: hand-over {r['handover_t']:.2f} s after B "
            f"(stage {stage}), {fell}; in a handstand "
            f"{r['up_s']:.1f} of {balance_s:.0f} s, "
            f"front feet wandered {100 * r.get('wander', 0.0):.1f} cm",
            flush=True,
        )
        rng = np.random.default_rng(seed)
        held, ups = 0, []
        for _ in range(draws):
            r = run(cfg, ctl, balance_s, errors=Errors.draw(rng))
            held += r["fell_t"] is None
            ups.append(r["up_s"])
        if draws:
            print(
                f"  with sim-to-real errors: stayed up {held}/{draws}, in a handstand "
                f"median {np.median(ups):.1f} s, worst {min(ups):.1f} s",
                flush=True,
            )


def video(load_run, checkpoint, path, balance_s, fps=30, size=(720, 1280)):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    cfg, ctl = _controller(load_run, checkpoint)
    frames = []
    state = {"n": 0}
    every = None

    renderer = None
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = 1.9, -12.0, 120.0

    def grab(sim):
        nonlocal renderer, every
        if renderer is None:
            sim.model.vis.global_.offwidth = max(
                sim.model.vis.global_.offwidth, size[1]
            )
            sim.model.vis.global_.offheight = max(
                sim.model.vis.global_.offheight, size[0]
            )
            renderer = mujoco.Renderer(sim.model, size[0], size[1])
            every = round(1.0 / (fps * sim.model.opt.timestep))
        state["n"] += 1
        if state["n"] % every:
            return
        cam.lookat[:] = [sim.data.qpos[0], sim.data.qpos[1], 0.3]
        renderer.update_scene(sim.data, cam)
        img = Image.fromarray(renderer.render())
        t = state["n"] * sim.model.opt.timestep
        label = f"{load_run} @ {checkpoint}   t = {t:5.2f} s   {sim.ctl.phase.name}"
        ImageDraw.Draw(img).text((20, 20), label, fill=(255, 255, 255))
        frames.append(np.asarray(img))

    r = run(cfg, ctl, balance_s, visual=True, on_substep=grab)
    imageio.mimwrite(
        path, frames, fps=fps, codec="libx264", quality=8, macro_block_size=8
    )
    print(f"wrote {path}: {len(frames)} frames, {len(frames) / fps:.1f} s; {r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load_run", required=True)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[-1])
    parser.add_argument("--balance_s", type=float, default=10.0)
    parser.add_argument(
        "--draws", type=int, default=0, help="random sim-to-real draws per checkpoint"
    )
    parser.add_argument(
        "--video", default=None, help="write an mp4 of the first checkpoint"
    )
    args = parser.parse_args()
    with torch.no_grad():
        if args.video:
            video(args.load_run, args.checkpoints[0], args.video, args.balance_s)
        else:
            score(args.load_run, args.checkpoints, args.balance_s, args.draws)


if __name__ == "__main__":
    main()
