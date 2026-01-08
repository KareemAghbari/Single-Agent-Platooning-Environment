import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation
from Follow1DEnv3 import Follow1DEnv3
from stable_baselines3 import DDPG
import numpy as np

# Create raw environment (not wrapped in DummyVecEnv)
env_raw = Follow1DEnv3(
    trajectory_file="DataSet.txt",
    car_id=None,
    dt=0.1
)

# Load trained DDPG model
model = DDPG.load("follow1d_ddpg_model_fixed", env=env_raw, device="cpu")

# Reset environment
obs, info = env_raw.reset()

# Set up figure
fig, ax = plt.subplots(figsize=(12, 2))
ax.set_ylim(0, 1)
ax.set_yticks([])
ax.set_xlabel("Position (m)")
ax.set_title("Leader-Follower Simulation")

# Create rectangles for cars
leader_box = Rectangle((env_raw.lead_x, 0.3), 5, 0.4, color='red', label="Leader")
ego_box = Rectangle((env_raw.ego_x, 0.3), 5, 0.4, color='blue', label="Ego")
ax.add_patch(leader_box)
ax.add_patch(ego_box)
ax.legend(loc="upper right")

scroll_window = 50  # width of the viewing window

def check_collision():
    leader_start = env_raw.lead_x
    leader_end = env_raw.lead_x + 5
    ego_start = env_raw.ego_x
    ego_end = env_raw.ego_x + 5
    return not (leader_end < ego_start or ego_end < leader_start)

def update(frame):
    global obs

    # Predict action from DDPG
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env_raw.step(action)
    env_raw.render()

    # Collision detection
    if check_collision():
        print("Collision detected! Terminating simulation.")
        plt.close()
        return leader_box, ego_box

    # Update rectangle positions
    leader_box.set_x(env_raw.lead_x)
    ego_box.set_x(env_raw.ego_x)

    # Scroll view to keep cars visible
    x_min = min(env_raw.ego_x, env_raw.lead_x) - 5
    x_max = max(env_raw.ego_x, env_raw.lead_x) + 5
    if x_max - x_min < scroll_window:
        x_max = x_min + scroll_window
    ax.set_xlim(x_min, x_max)

    # Stop animation if episode is done
    if done or truncated:
        plt.close()

    return leader_box, ego_box

# Animate
ani = FuncAnimation(fig, update, frames=500, interval=50, blit=False)
plt.show()
