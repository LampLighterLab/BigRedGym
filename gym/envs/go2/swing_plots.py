"""Plot the measurements used by the Go2 swing rewards during playback."""

import numpy as np

from gym.envs.go2.contact_plots import gait_contact_figure


class SwingPlots:
    def __init__(self, env, output_dir):
        self.env = env
        self.output_dir = output_dir
        feet = env.robot_layout.body_groups["feet"]
        self.foot_labels = [name.split("_", 1)[0] for name in feet]
        self.dt = env.dt / env.cfg.control.decimation
        self.threshold_bw = env.cfg.swing.contact_threshold_bw
        self.stance = []
        self.contacts = []
        self.targets = []
        self.measured = []
        self.episode_axis_travel = []

    def __enter__(self):
        self.env.swing_observer = self.record
        return self

    def __exit__(self, *_exc):
        self.env.swing_observer = None
        if self.stance:
            self.save()

    def record(
        self, in_stance, height_scored, clearance, length_scored, displacement,
        episode_displacement,
    ):
        length_scored = length_scored[0].numpy()
        self.episode_axis_travel.append(
            np.where(length_scored, episode_displacement[0].numpy(), np.nan)
        )

        self.stance.append(in_stance[0].numpy().copy())
        self.contacts.append(self.env.measured_grf[0].numpy() > self.threshold_bw)
        self.targets.append(np.stack((
            self.env.swing_height_command[0].numpy(),
            self.env.swing_length_command[0].numpy(),
        )))
        self.measured.append(np.stack((
            np.where(height_scored[0].numpy(), clearance[0].numpy(), np.nan),
            np.where(length_scored, displacement[0].numpy(), np.nan),
        )))

    def save(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self.output_dir.mkdir(parents=True, exist_ok=True)
        edges = self.dt * np.arange(len(self.stance) + 1)
        time = edges[1:]
        targets = 100 * np.stack(self.targets)
        measured = 100 * np.stack(self.measured)
        episode_axis_travel = 100 * np.stack(self.episode_axis_travel)

        fig, axes = plt.subplots(
            len(self.foot_labels), 2, sharex=True, sharey="col",
            figsize=(11, 8), layout="constrained",
        )
        fig.suptitle("Swing target tracking by foot")
        for leg, name in enumerate(self.foot_labels):
            for metric, ax in enumerate(axes[leg]):
                target = targets[:, metric, leg]
                actual = measured[:, metric, leg]
                ax.step(
                    time, target, where="post", color="#1f77b4", label="Target",
                )
                if metric == 1:
                    episode_travel = episode_axis_travel[:, leg]
                    scored = np.isfinite(episode_travel)
                    ax.scatter(
                        time[scored], episode_travel[scored], s=14,
                        marker="x", color="#666666", label="Episode-start axis",
                    )
                scored = np.isfinite(actual)
                ax.scatter(
                    time[scored], actual[scored], s=13, color="#ff7f0e",
                    label="Takeoff heading (reward)" if metric == 1 else "Measured",
                    zorder=3,
                )
                ylabel = f"{name} (cm)"
                if scored.any():
                    mae = np.abs(actual[scored] - target[scored]).mean()
                    ylabel += f"\nMAE {mae:.2f}"
                ax.set_ylabel(ylabel)
                ax.grid(alpha=0.2)
        axes[0, 0].set_title("Foot clearance at scheduled swing apex")
        axes[0, 1].set_title("Swing displacement at scheduled touchdown")
        axes[0, 0].legend(loc="upper right", fontsize="small", ncol=2)
        axes[0, 1].legend(loc="lower left", fontsize="small")
        for ax in axes[-1]:
            ax.set_xlabel("Time (s)")
        self._save_figure(plt, fig, "swing_tracking.png")

        fig = gait_contact_figure(
            edges, np.stack(self.stance), np.stack(self.contacts), self.foot_labels,
            title="Gait: scheduled stance versus actual foot contact",
            target_label="Scheduled stance", threshold_bw=self.threshold_bw,
        )
        self._save_figure(plt, fig, "gait_contact.png")

    def _save_figure(self, plt, figure, name):
        path = self.output_dir / name
        figure.savefig(path, dpi=180)
        plt.close(figure)
        print(f"Saved swing plot: {path.resolve()}")
