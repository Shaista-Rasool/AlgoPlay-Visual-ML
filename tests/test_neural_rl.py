"""
ML LAB - Unit Tests for Neural Networks and Reinforcement Learning Modules
"""

import unittest
import numpy as np
from algorithms.neural_networks import train_single_neuron_perceptron, train_mlp_network
from algorithms.reinforcement_learning import train_q_learning, GridWorldEnv


class TestNeuralAndRL(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        # 2D linearly separable data
        self.X_train = np.array([[-2.0, -2.0], [-1.0, -1.5], [1.5, 1.5], [2.0, 2.0]])
        self.y_train = np.array([0, 0, 1, 1])
        self.X_test = np.array([[-1.5, -1.0], [1.8, 1.2]])
        self.y_test = np.array([0, 1])

    def test_single_neuron_perceptron(self):
        res = train_single_neuron_perceptron(self.X_train, self.y_train, self.X_test, self.y_test, max_iter=100)
        self.assertIn("weights", res)
        self.assertIn("bias", res)
        self.assertEqual(len(res["weights"]), 2)
        self.assertGreaterEqual(res["test_metrics"]["Accuracy"], 0.9)

    def test_mlp_network(self):
        res = train_mlp_network(self.X_train, self.y_train, self.X_test, self.y_test, hidden_layer_sizes=(4,), max_iter=200)
        self.assertIn("train_metrics", res)
        self.assertGreaterEqual(res["test_metrics"]["Accuracy"], 0.9)

    def test_gridworld_env(self):
        env = GridWorldEnv(size=4)
        s = env.reset()
        self.assertEqual(s, (0, 0))

        # Step right
        next_s, r, done = env.step(1)
        self.assertEqual(next_s, (0, 1))
        self.assertFalse(done)

    def test_q_learning_training(self):
        res = train_q_learning(episodes=100, alpha=0.3, gamma=0.9, epsilon=0.2, grid_size=4)
        self.assertEqual(res["Q"].shape, (4, 4, 4))
        self.assertEqual(len(res["episode_rewards"]), 100)
        self.assertGreater(len(res["optimal_path"]), 1)


if __name__ == "__main__":
    unittest.main()
