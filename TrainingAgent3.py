import numpy as np
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from Follow1DEnv3 import Follow1DEnv3

# Create environment
env = Follow1DEnv3(
    trajectory_file="DataSet.txt",
    car_id=None,  # random car every episode
    dt=0.1
)

env = Monitor(env)
env = DummyVecEnv([lambda: env])

# Action noise for exploration
n_actions = env.action_space.shape[0]
action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.5*np.ones(n_actions))

# DDPG agent
model = DDPG(
    policy="MlpPolicy",
    env=env,
    action_noise=action_noise,
    verbose=1,
    device="cpu"
)

# Train agent
total_timesteps = 300_000  # Might need longer training
model.learn(total_timesteps=total_timesteps)

# Save trained model
model.save("follow1d_ddpg_model_fixed")

