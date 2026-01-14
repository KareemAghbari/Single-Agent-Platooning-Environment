# Single-Agent Platooning Environment (Gymnasium + DDPG)

A custom 1D leader–follower platooning environment built with Gymnasium. A continuous-control agent learns longitudinal acceleration control to follow a dataset-driven lead vehicle while maintaining a safe headway.

This repository includes:

- A Gymnasium-compatible environment with normalized observations and a continuous acceleration action space
- A DDPG training script using Stable-Baselines3
- A lightweight Matplotlib animation script for qualitative evaluation

## Repository Contents

- `Follow1DEnv3.py`: Gymnasium environment (trajectory playback, follower dynamics, reward shaping)
- `TrainingAgent3.py`: DDPG training entrypoint (Monitor + DummyVecEnv + action noise)
- `EvalScript3.py`: Loads a trained model and animates leader–follower motion

## Setup

### Requirements

- Python 3.9+ recommended
- Packages: `numpy`, `gymnasium`, `stable-baselines3`, `matplotlib`

Install:

```bash
pip install -r requirements.txt
```

### Dataset

The environment expects a text file containing lead-vehicle speed trajectories. By default the scripts use:

- `DataSet.txt` in the same directory as `Follow1DEnv3.py`

Only two columns are read from the dataset:

```python
data = np.loadtxt(full_path, usecols=(0, 4))
car_ids = data[:, 0].astype(int)
speeds = data[:, 1].astype(np.float32)
```

Filtering performed at load time:

- Speeds under 3 m/s are removed
- Only car IDs with at least 200 unique speed values are retained

If your dataset schema differs, update the `usecols` and filtering logic in `_load_dataset()`.

## Run

### Train

```bash
python TrainingAgent3.py
```

Training wraps the environment with `Monitor` (episode stats) and `DummyVecEnv` (required by SB3). Exploration is added via Gaussian action noise:

```python
n_actions = env.action_space.shape[-1]
action_noise = NormalActionNoise(
    mean=np.zeros(n_actions),
    sigma=0.5 * np.ones(n_actions)
)
```

The trained model is saved to `follow1d_ddpg_model_fixed.zip`.

### Evaluate (Animation)

```bash
python EvalScript3.py
```

This script loads the saved model, steps the environment and animates the leader and ego vehicles as rectangles on a scrolling x-axis window.

## Environment Details

### Action Space

A single continuous acceleration command is used:

```python
self.action_space = spaces.Box(
    low=np.array([-self.d_max], dtype=np.float32),
    high=np.array([self.a_max], dtype=np.float32),
    dtype=np.float32
)
```

In `step()` the action is clamped into bounds before applying dynamics.

### Observation Space

The observation is a 4D normalized state vector:

```python
dx_norm = np.clip(self.get_relative_distance() / self.max_gap_dist, -0.2, 1.0)
rel_v_norm = np.clip(self.get_relative_velocity() / self.v_max, -1.0, 1.0)

return np.array(
    [
        self.ego_vx / self.v_max,
        self.lead_vx / self.v_max,
        dx_norm,
        rel_v_norm
    ],
    dtype=np.float32
)
```

This keeps the learning scale stable and prevents large raw distances or speeds from dominating optimization.

### Dynamics

Leader speed is replayed from the dataset each step, while the follower updates via basic kinematics:

```python
self.lead_vx = float(self.lead_speeds[self.traj_index])

self.ego_vx = np.clip(self.ego_vx + accel * self.dt, 0.0, self.v_max)

self.ego_x += self.ego_vx * self.dt + 0.5 * accel * (self.dt ** 2)
self.lead_x += self.lead_vx * self.dt
```

### Reward Shaping

The reward combines headway safety, time-gap tracking and control smoothness:

```python
reward += np.exp(-((time_gap - self.desired_gap) / 0.5) ** 2) * 0.5
reward -= 0.05 * (action[0] ** 2)
return np.clip(reward, -1.0, 1.0)
```

- The Gaussian term rewards time gaps near `desired_gap`
- The quadratic penalty discourages excessive acceleration magnitude
- Unsafe following distances receive hard negative rewards

### Termination and Truncation

Episodes terminate early if distance constraints are violated and truncate when the dataset trajectory ends:

```python
if self.get_relative_distance() < self.min_gap_dist:
    terminated = True
if self.get_relative_distance() > self.max_gap_dist:
    terminated = True

truncated = self.steps >= self.max_steps
```

## Notes for Reproducibility

- `reset(seed=...)` uses NumPy’s RNG to select a trajectory and initial conditions deterministically
- To debug on a fixed vehicle, set `car_id=<id>` when constructing `Follow1DEnv3`

## License

Add a license file if you plan to share this publicly outside a class or portfolio context.
