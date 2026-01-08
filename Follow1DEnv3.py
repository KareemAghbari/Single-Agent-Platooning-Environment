import numpy as np
import gymnasium as gym
from gymnasium import spaces
import os


class Follow1DEnv3(gym.Env):
   
    metadata = {'render_modes': ['human'], 'render_fps': 4}

    # Initializing all the settings/parameters for the environment
    def __init__(
        self,
        trajectory_file: str,     # file with real speed trajectories for the lead car
        car_id=None,              # if provided, always use this car's data (otherwise random)
        dt: float = 0.1,          # simulation time step (seconds)
        desired_gap: float = 1.5, # desired time gap (seconds)
        min_gap: float = 0.5,     # minimum allowed distance gap (meters)
        max_gap: float = 90.0,    # maximum allowed distance gap (meters)
        v_max: float = 30.0,      # max ego speed (m/s)
        a_max: float = 1.5,       # max acceleration (m/s^2)
        d_max: float = 1.5,       # max deceleration magnitude (m/s^2)
        step_penalty: float = 0.0,# (not used much here, but could penalize each step)
        vehicle_length: float = 5.0 # lead car length so distance is bumper-to-bumper
    ):
        super().__init__()

        # Save settings so we can use them everywhere
        self.dt = dt
        self.desired_gap = desired_gap
        self.min_gap_dist = min_gap
        self.max_gap_dist = max_gap
        self.v_max = v_max
        self.a_max = a_max
        self.d_max = d_max
        self.step_penalty = step_penalty
        self.vehicle_length = vehicle_length
        self.fixed_car_id = car_id

        # Load all car IDs + their speed data from the dataset file
        # filter to only "valid" cars with enough unique speeds
        self.all_car_ids, self.all_speeds, self.unique_car_ids = self._load_dataset(trajectory_file)
    
        # The agent outputs ONE continuous value = acceleration
        # Negative means braking, positive means accelerating
        self.action_space = spaces.Box(
            low=np.array([-self.d_max], dtype=np.float32),
            high=np.array([self.a_max], dtype=np.float32),
            dtype=np.float32
        )

        # We normalize stuff so learning is easier (keeps values roughly in [-1, 1] range)
        # [ego_v_norm, lead_v_norm, distance_norm, relative_speed_norm]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, -0.2, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        # Initialize state variables (positions, speeds, counters)
        self.reset_state()

    # Loads the dataset and filters out weird/low-quality trajectories
    def _load_dataset(self, trajectory_file: str):
        # Get full path to the dataset file (relative to this python file)
        base_dir = os.path.dirname(os.path.abspath(__file__))
        full_path = os.path.join(base_dir, trajectory_file)

        # Load only columns: (0) car ID and (4) speed
        data = np.loadtxt(full_path, usecols=(0, 4))

        car_ids = data[:, 0].astype(int)
        speeds = data[:, 1].astype(np.float32)

        # Filter out speeds under 3 m/s
        valid_indices = speeds >= 3
        car_ids = car_ids[valid_indices]
        speeds = speeds[valid_indices]

        # Keep only car IDs that have at least 200 unique speed values
        unique_ids = np.unique(car_ids)
        valid_ids = []
        for car_id in unique_ids:
            car_speeds = speeds[car_ids == car_id]
            if len(np.unique(car_speeds)) >= 200:
                valid_ids.append(car_id)

        # Only keep the valid IDs in the final arrays
        valid_indices = np.isin(car_ids, valid_ids)
        car_ids = car_ids[valid_indices]
        speeds = speeds[valid_indices]

        return car_ids, speeds, np.array(valid_ids)

    # Reset internal state variables (positions, speeds, counters)
    def reset_state(self):
        self.lead_x = 0.0   # lead car position
        self.ego_x = 0.0    # ego car position
        self.lead_vx = 0.0  # lead car speed
        self.ego_vx = 0.0   # ego car speed
        self.steps = 0      # how many steps in the episode so far
        self.traj_index = 0 # index into the lead car trajectory

    # Gym reset: starts a new episode
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = np.random.default_rng(seed) 

        # Pick which car ID to use for this episode
        if self.fixed_car_id is None:
            self.current_car_id = int(rng.choice(self.unique_car_ids))  # random valid car
        else:
            self.current_car_id = int(self.fixed_car_id)  # fixed car (debugging/testing)

        # Pull out the lead car speeds for that ID
        mask = (self.all_car_ids == self.current_car_id)
        car_speeds = self.all_speeds[mask]

        # Store lead speed trace (this is what the leader will follow)
        self.lead_speeds = car_speeds[:car_speeds.size]

        # Episode length = length of the speed trace
        self.max_steps = len(self.lead_speeds)

        # Reset positions and counters
        self.reset_state()

        # Randomize starting positions
        # Lead starts ahead, ego starts near 0
        self.lead_x = float(rng.uniform(30.0, 80.0))
        self.ego_x = float(rng.uniform(0.0, 5.0))

        # Lead speed comes from the dataset, ego is a fraction of that (so it needs to catch up sometimes)
        self.lead_vx = float(self.lead_speeds[0])
        self.ego_vx = max(0.0, self.lead_vx * (0.3 + 0.4 * rng.random()))  # 30%-70% of lead speed

        # Return initial observation and info
        return self._obs(), {"car_id": self.current_car_id}


    # Distance from ego front bumper to lead rear bumper
    def get_relative_distance(self) -> float:
        return self.lead_x - (self.ego_x + self.vehicle_length)

    # Time gap = distance / ego speed (with correction to avoid dividing by 0)
    def get_time_gap(self) -> float:
        ego_speed_safe = max(self.ego_vx, 1e-3)
        return self.get_relative_distance() / ego_speed_safe

    # Relative velocity (positive means lead is pulling away)
    def get_relative_velocity(self) -> float:
        return self.lead_vx - self.ego_vx

    # Observation function (normalized values for the agent)
    def _obs(self):
        # Normalize distance by max_gap_dist so it stays in a nice range
        dx_norm = np.clip(self.get_relative_distance() / self.max_gap_dist, -0.2, 1.0)
        # Normalize relative speed by v_max
        rel_v_norm = np.clip(self.get_relative_velocity() / self.v_max, -1.0, 1.0)

        # Return observation vector
        return np.array(
            [
                self.ego_vx / self.v_max,   # ego speed normalized
                self.lead_vx / self.v_max,  # lead speed normalized
                dx_norm,                    # distance normalized
                rel_v_norm                  # relative speed normalized
            ],
            dtype=np.float32
        )

    # Reward function (what the agent is trying to maximize)
    def calculate_reward(self, action):
        dx = self.get_relative_distance()
        time_gap = self.get_time_gap()
        rel_v = self.get_relative_velocity()

        reward = 0.0

        # Reward for safe distance. If not too close, give a small reward.
        if dx >= self.min_gap_dist + 1.0:
            reward += 0.1

        # This gives the most reward when time_gap is close to desired_gap.
        reward += np.exp(-((time_gap - self.desired_gap) / 0.5) ** 2) * 0.5

        # Penalize huge accelerations
        reward -= 0.05 * (action[0] ** 2)

        # If we get too close, a big negative reward.
        if dx < self.min_gap_dist:
            reward = -1.0
        elif dx < self.min_gap_dist + 0.5:
            reward = -0.5

        # If the ego is super far away, we also penalize it.
        if dx > self.max_gap_dist:
            reward = -0.5

        # Clip the reward so it stays bounded
        return np.clip(reward, -1.0, 1.0)

    # Step function: apply action, update the world, return new info
    def step(self, action):
        # Clamp the action into allowed acceleration range
        accel = float(np.clip(action[0], -self.d_max, self.a_max))

        # Leader follows the recorded speed trajectory
        self.lead_vx = float(self.lead_speeds[self.traj_index])

        # Update ego speed using physics: v = v + a*dt
        self.ego_vx = np.clip(self.ego_vx + accel * self.dt, 0.0, self.v_max)

        # Update positions using basic kinematics
        self.ego_x += self.ego_vx * self.dt + 0.5 * accel * (self.dt ** 2)
        self.lead_x += self.lead_vx * self.dt

        # Compute reward after the move
        reward = self.calculate_reward(action)

        # Termination (episode ends early if too close or too far)
        terminated = False
        if self.get_relative_distance() < self.min_gap_dist:
            terminated = True
        if self.get_relative_distance() > self.max_gap_dist:
            terminated = True

        # Truncation if step limit reached
        truncated = self.steps >= self.max_steps

        # Update counters
        self.steps += 1
        self.traj_index = min(self.traj_index + 1, len(self.lead_speeds) - 1)

        # Return standard Gym output
        return self._obs(), reward, terminated, truncated, {}

    # Simple text render (prints out the current situation)
    def render(self):
        dx = self.get_relative_distance()
        tg = self.get_time_gap()
        print(f"Car ID: {self.current_car_id}")
        print(f"Step {self.steps}")
        print(f"Leader: x={self.lead_x:.2f}, v={self.lead_vx:.2f}")
        print(f"Ego:    x={self.ego_x:.2f}, v={self.ego_vx:.2f}")
        print(f"Distance: {dx:.2f} m, Time gap: {tg:.2f} s")
        print("---")
