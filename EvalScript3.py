import os

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation

from stable_baselines3 import DDPG

from Follow1DEnv3 import Follow1DEnv3


DATASET_PATH = os.environ.get("PLATOON_DATASET", "data/DataSet.txt")
MODEL_BASENAME = "follow1d_ddpg_model_fixed"
DT = 0.1

SCROLL_WINDOW_METERS = 60.0
MAX_FRAMES = 2000
INTERVAL_MS = 50


def main():
    env = Follow1DEnv3(
        trajectory_file=DATASET_PATH,
        car_id=None,
        dt=DT,
    )

    model = DDPG.load(f"{MODEL_BASENAME}.zip", env=env, device="cpu")

    obs, info = env.reset(seed=0)
    done = False
    truncated = False

    fig, ax = plt.subplots()
    ax.set_ylim(-1.0, 1.0)
    ax.set_yticks([])
    ax.set_xlabel("Position (m)")
    ax.set_title("1D Platooning Evaluation")

    car_h = 0.35
    leader_box = Rectangle((env.lead_x, -car_h / 2), env.vehicle_length, car_h)
    ego_box = Rectangle((env.ego_x, -car_h / 2), env.vehicle_length, car_h)

    ax.add_patch(leader_box)
    ax.add_patch(ego_box)

    text = ax.text(0.02, 0.92, "", transform=ax.transAxes)

    def set_viewport():
        x_min = min(env.ego_x, env.lead_x) - 10.0
        x_max = max(x_min + SCROLL_WINDOW_METERS, env.lead_x + env.vehicle_length + 10.0)
        ax.set_xlim(x_min, x_max)

    set_viewport()

    def update(_frame):
        nonlocal obs, done, truncated

        if done or truncated:
            plt.close(fig)
            return leader_box, ego_box

        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, _info = env.step(action)

        leader_box.set_x(env.lead_x)
        ego_box.set_x(env.ego_x)
        set_viewport()

        dx = env.get_relative_distance()
        tg = env.get_time_gap()

        text.set_text(
            f"dx={dx:.2f} m  time_gap={tg:.2f} s  reward={reward:.3f}  car_id={env.current_car_id}"
        )

        return leader_box, ego_box

    animation = FuncAnimation(fig, update, frames=MAX_FRAMES, interval=INTERVAL_MS, blit=False)
    plt.show()


if __name__ == "__main__":
    main()
