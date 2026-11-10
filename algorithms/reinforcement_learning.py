"""
ML LAB - Reinforcement Learning Engine (Q-Learning Gridworld)
Interactive MDP environment where an agent learns an optimal navigation policy.
"""

from typing import Dict, Any, List, Tuple
import numpy as np


class GridWorldEnv:
    """4x4 Gridworld with Goal, Pits, and obstacle hazards."""

    def __init__(self, size: int = 4):
        self.size = size
        self.start_state = (0, 0)
        self.goal_state = (size - 1, size - 1)
        self.pit_states = [(1, 1), (2, 2)]
        self.state = self.start_state

        # Actions: 0: Up, 1: Right, 2: Down, 3: Left
        self.actions = [(-1, 0), (0, 1), (1, 0), (0, -1)]

    def reset(self) -> Tuple[int, int]:
        self.state = self.start_state
        return self.state

    def step(self, action_idx: int) -> Tuple[Tuple[int, int], float, bool]:
        dr, dc = self.actions[action_idx]
        nr = max(0, min(self.size - 1, self.state[0] + dr))
        nc = max(0, min(self.size - 1, self.state[1] + dc))
        self.state = (nr, nc)

        if self.state == self.goal_state:
            return self.state, 10.0, True
        elif self.state in self.pit_states:
            return self.state, -10.0, True
        else:
            return self.state, -0.2, False


def train_q_learning(
    episodes: int = 150,
    alpha: float = 0.2,
    gamma: float = 0.9,
    epsilon: float = 0.2,
    grid_size: int = 4,
) -> Dict[str, Any]:
    """
    Trains a Q-Learning agent on GridWorld and tracks learning progress.
    """
    env = GridWorldEnv(size=grid_size)
    # Q-table: shape (grid_size, grid_size, 4 actions)
    Q = np.zeros((grid_size, grid_size, 4))
    episode_rewards = []

    for ep in range(episodes):
        state = env.reset()
        done = False
        total_r = 0
        steps = 0

        while not done and steps < 30:
            steps += 1
            # Epsilon-greedy action choice
            if np.random.rand() < epsilon:
                action = np.random.randint(4)
            else:
                action = int(np.argmax(Q[state[0], state[1]]))

            next_state, reward, done = env.step(action)
            total_r += reward

            # Bellman equation update
            best_next = np.max(Q[next_state[0], next_state[1]])
            Q[state[0], state[1], action] += alpha * (reward + gamma * best_next - Q[state[0], state[1], action])

            state = next_state

        episode_rewards.append(total_r)

    # Roll out optimal test trajectory using learned greedy policy
    test_env = GridWorldEnv(size=grid_size)
    path = [test_env.reset()]
    done = False
    test_steps = 0
    while not done and test_steps < 25:
        test_steps += 1
        s = path[-1]
        a = int(np.argmax(Q[s[0], s[1]]))
        next_s, _, done = test_env.step(a)
        path.append(next_s)

    # Value map: max Q across all 4 actions per cell
    value_map = np.max(Q, axis=2)

    return {
        "Q": Q,
        "value_map": value_map,
        "episode_rewards": episode_rewards,
        "optimal_path": path,
        "episodes": episodes,
        "grid_size": grid_size,
        "goal_reached": (path[-1] == (grid_size - 1, grid_size - 1)),
    }
