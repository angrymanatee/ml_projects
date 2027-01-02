from enum import IntEnum
from typing import Any

import gymnasium as gym
import numpy as np


class SimpleMDP(gym.Env):
    class State(IntEnum):
        A = 0
        B = 1

    class Action(IntEnum):
        STAY = 0
        MOVE = 1

    def __init__(self, action_success_prob: float = 0.8, horizon: int = 10) -> None:
        self.observation_space = gym.spaces.Discrete(2)
        self.action_space = gym.spaces.Discrete(2)
        self.horizon = horizon
        stay = np.eye(2)
        move = stay[::-1]
        # Both indexed [state, action, next_state]
        self.transition_probs = np.stack(
            [
                action_success_prob * stay + (1 - action_success_prob) * move,
                action_success_prob * move + (1 - action_success_prob) * stay,
            ],
            axis=1,
        )
        self.rewards = np.zeros((len(self.State), len(self.Action), len(self.State)))
        self.rewards[self.State.B, :, self.State.B] = 1.0

        self.state = self.State.A
        self.num_steps = 0

    def reset(self, *, seed: int | None = None, options: Any = None):
        super().reset(seed=seed)
        self.state = self.State.A
        self.num_steps = 0
        return self.state, {}

    def step(self, action: int):
        probs = self.transition_probs[self.state, action]
        next_state = int(self.np_random.choice(2, p=probs))
        reward = float(self.rewards[self.state, action, next_state])
        self.state = next_state
        self.num_steps += 1
        # The horizon is part of the task, so this is termination, not truncation
        return next_state, reward, self.num_steps >= self.horizon, False, {}

    def __str__(self) -> str:
        return f"<SimpleMDP{{ {self.state=}, {self.num_steps=} }}>"
