"""Point navigation that mimics solo maze_bots without Godot, walls or traps."""

import math
from typing import Any

import gymnasium as gym
import numpy as np

# All from maze_bots
MAX_SPEED = 5.0  # m/s
MAX_TURN_RATE = 3.0  # rad/s
FRAME_DT = 1 / 60  # s
FRAMES_PER_STEP = 8
REACH_DISTANCE = 0.75  # m, goal radius plus player radius
MIN_START_DISTANCE = 6.0  # m, from spawn to goal
GOAL_REWARD = 10.0
STEP_PENALTY = 0.1


class PointNav(gym.Env):
    """Drive a point to a goal, from a random position and heading.

    Actions are [forward, strafe right, turn left], each in [-1, 1]. Observations are
    [cos(bearing), sin(bearing), log(1 + distance)] of the goal in the body frame, with
    the bearing positive to the right.

    Args:
        shape: Size in meters of the area that spawns and goals are drawn from. Nothing
            stops the point from leaving it.
        discount: Must equal the trainer's, or the distance shaping changes which
            policy is best.
        max_steps: Steps before the episode is truncated.
    """

    def __init__(
        self,
        shape: tuple[float, float] = (9.0, 19.0),
        discount: float = 0.99,
        max_steps: int = 100,
    ) -> None:
        if math.hypot(*shape) <= MIN_START_DISTANCE:
            raise ValueError(f"{shape=} can't fit a start {MIN_START_DISTANCE} m away")
        self.shape = np.array(shape)
        self.discount = discount
        self.max_steps = max_steps
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.observation_space = gym.spaces.Box(
            np.array([-1.0, -1.0, 0.0], dtype=np.float32),
            np.array([1.0, 1.0, np.inf], dtype=np.float32),
        )
        self.goal_position = np.zeros(2)
        self.state = np.zeros(3)  # x, y, heading (counterclockwise from +x)
        self.n_steps = 0

    def reset(
        self, *, seed: int | None = None, options: Any = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.n_steps = 0
        while True:
            self.state[:2] = self.np_random.uniform(-self.shape / 2, self.shape / 2)
            self.goal_position = self.np_random.uniform(-self.shape / 2, self.shape / 2)
            if self._get_distance() >= MIN_START_DISTANCE:
                break
        self.state[2] = self.np_random.uniform(-np.pi, np.pi)
        return self._get_observation(), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        forward, strafe, turn = np.clip(action, -1.0, 1.0).tolist()
        # Otherwise moving diagonally would be faster than MAX_SPEED
        speed = MAX_SPEED / max(1.0, math.hypot(forward, strafe))

        previous_distance = self._get_distance()
        reached_goal = False
        # Frame by frame, because one step moves far enough to jump past the goal's edge
        for _ in range(FRAMES_PER_STEP):
            cos, sin = math.cos(self.state[2]), math.sin(self.state[2])
            self.state[0] += FRAME_DT * speed * (forward * cos + strafe * sin)
            self.state[1] += FRAME_DT * speed * (forward * sin - strafe * cos)
            self.state[2] += FRAME_DT * MAX_TURN_RATE * turn
            if self._get_distance() <= REACH_DISTANCE:
                reached_goal = True
                break

        self.n_steps += 1
        truncated = not reached_goal and self.n_steps >= self.max_steps
        reward = -STEP_PENALTY
        if reached_goal:
            reward += GOAL_REWARD
        elif not truncated:  # maze_bots pays no shaping on an episode's last step
            reward += previous_distance - self.discount * self._get_distance()
        info = {"is_success": reached_goal} if reached_goal or truncated else {}
        return self._get_observation(), reward, reached_goal, truncated, info

    def _get_distance(self) -> float:
        return math.dist(self.state[:2], self.goal_position)

    def _get_observation(self) -> np.ndarray:
        offset_x, offset_y = self.goal_position - self.state[:2]
        cos, sin = math.cos(self.state[2]), math.sin(self.state[2])
        ahead = offset_x * cos + offset_y * sin
        right = offset_x * sin - offset_y * cos
        bearing = math.atan2(right, ahead)
        return np.array(
            [math.cos(bearing), math.sin(bearing), math.log1p(self._get_distance())],
            dtype=np.float32,
        )
