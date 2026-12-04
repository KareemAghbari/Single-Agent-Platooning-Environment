import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise
import torch

from Follow1DEnv3 import Follow1DEnv3


class SyntheticFollow(Follow1DEnv3):
    def __init__(self, braking_drop):
        self.braking_drop = braking_drop
        super().__init__(trajectory_file="")

    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        # Start in a following state so the benchmark measures braking, not catch-up.
        self.ego_vx = self.lead_vx * self.np_random.uniform(.90, 1.05)
        gap = self.ego_vx * self.np_random.uniform(1.3, 1.9)
        self.ego_x = self.lead_x - self.vehicle_length - gap
        return self._obs(), info

    def _load_dataset(self, trajectory_file):
        time = np.arange(600) * .1
        speed = 20 - self.braking_drop * np.clip((time - 15) / 7, 0, 1)
        speed += self.braking_drop * np.clip((time - 31) / 10, 0, 1)
        ids = np.zeros(time.size, dtype=int)
        return ids, speed, np.array([0])


def baseline(env, obs):
    speed = float(obs[0]) * env.v_max
    gap = float(obs[2]) * env.max_gap_dist
    relative = float(obs[3]) * env.v_max
    return np.array([np.clip(.2 * (gap - env.desired_gap * speed) + relative,
                             -env.d_max, env.a_max)], dtype=np.float32)


def rollout(controller, seed, drop):
    env = SyntheticFollow(drop)
    obs, _ = env.reset(seed=seed)
    rows = []
    for _ in range(len(env.lead_speeds)):
        action = controller(env, obs)
        obs, _, terminated, _, _ = env.step(action)
        rows.append((env.lead_vx, env.ego_vx, env.get_relative_distance(), env.get_time_gap()))
        if terminated:
            break
    env.close()
    return not terminated, np.asarray(rows)


def render(output, trace, name, stem):
    time = np.arange(1, len(trace) + 1) * .1
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 4.7), sharex=True, layout="constrained")
    axes[0].plot(time, trace[:, 0], "k--", label="Lead")
    axes[0].plot(time, trace[:, 1], color="#147f91", label="Follower")
    axes[0].set(title=f"Synthetic braking and acceleration | {name}", ylabel="Speed (m/s)")
    axes[0].legend()
    axes[1].plot(time, trace[:, 3], color="#147f91")
    axes[1].axhline(1.5, color="black", linestyle="--", label="1.5 s target")
    axes[1].set(xlabel="Time (s)", ylabel="Headway (s)")
    axes[1].legend()
    fig.savefig(output / f"{stem}-response.png", dpi=150)
    plt.close(fig)

    fig, (road, plot) = plt.subplots(2, 1, figsize=(7.2, 3.6), layout="constrained")
    road.set(xlim=(-100, 15), ylim=(-.6, .6), yticks=[], xlabel="Distance relative to lead (m)")
    road.axhline(0, color="#cad1d8", linewidth=16, zorder=0)
    cars = road.scatter([0, -40], [0, 0], c=["#203145", "#147f91"], marker="s", s=160)
    plot.plot(time, trace[:, 0], "k--", label="Lead")
    plot.plot(time, trace[:, 1], color="#147f91", label="Follower")
    plot.set(xlabel="Time (s)", ylabel="Speed (m/s)")
    plot.legend(loc="lower right")
    cursor = plot.axvline(0, color="#d95d39")

    def update(i):
        cars.set_offsets([[0, 0], [-trace[i, 2] - 5, 0]])
        cursor.set_xdata([time[i], time[i]])
        road.set_title(f"{name} | Synthetic input | Headway {trace[i, 3]:.2f} s")

    animation = FuncAnimation(fig, update, frames=range(0, len(time), 8))
    animation.save(output / f"{stem}.gif", writer=PillowWriter(fps=12), dpi=105)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare car-following controllers on synthetic inputs.")
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--train-steps", type=int, default=25000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    training = SyntheticFollow(5.)
    model = DDPG("MlpPolicy", training, seed=17, device="cpu", learning_starts=500,
                 train_freq=(1, "step"), gradient_steps=1,
                 action_noise=NormalActionNoise(np.zeros(1), .25*np.ones(1)),
                 policy_kwargs={"net_arch": [64, 64]})
    model.learn(args.train_steps)
    training.close()
    comparison = []
    for name, controller in (("Feedback", baseline), ("DDPG", lambda env, obs: model.predict(obs, deterministic=True)[0])):
        trials = [rollout(controller, seed, drop) for drop in (4., 7.) for seed in range(100, 120)]
        completed = [trace for success, trace in trials if success]
        mae = np.mean([np.mean(abs(trace[100:, 3] - 1.5)) for trace in completed]) if completed else None
        comparison.append((name, len(completed), mae))
        print(name, len(completed), "/", len(trials), "| headway MAE", mae, flush=True)
    fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
    bars = ax.bar([r[0] for r in comparison], [r[1] for r in comparison], color=["#147f91", "#485b85"])
    ax.bar_label(bars)
    ax.set(ylim=(0, 45), ylabel="Completed scenarios out of 40", title="Held-out synthetic braking profiles")
    fig.savefig(args.output / "controller-comparison.png", dpi=150)
    plt.close(fig)
    success, trace = rollout(baseline, 100, 7.)
    assert success
    render(args.output, trace, "Feedback baseline", "car-following")
    for drop in (7., 4.):
        success, learned = rollout(lambda env, obs: model.predict(obs, deterministic=True)[0], 100, drop)
        if success:
            render(args.output, learned, "DDPG", "ddpg-following")
            break


if __name__ == "__main__":
    main()
