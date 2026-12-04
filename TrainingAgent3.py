import os

import numpy as np
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from Follow1DEnv3 import Follow1DEnv3


DATASET_PATH = os.environ.get("PLATOON_DATASET", "data/DataSet.txt")
MODEL_BASENAME = "follow1d_ddpg_model_fixed"
TOTAL_TIMESTEPS = 300_000
DT = 0.1


def make_env():
    env = Follow1DEnv3(
        trajectory_file=DATASET_PATH,
        car_id=None,  # random car each episode
        dt=DT,
    )
    return Monitor(env)


def main():
    env = DummyVecEnv([make_env])

    n_actions = env.action_space.shape[-1]
    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=0.5 * np.ones(n_actions),
    )

    model = DDPG(
        policy="MlpPolicy",
        env=env,
        action_noise=action_noise,
        verbose=1,
        device="cpu",
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    model.save(MODEL_BASENAME)


if __name__ == "__main__":
    main()
