import gymnasium as gym
import numpy as np
import torch

from policy import PolicyNet
from reinforce import compute_returns, train


def test_compute_returns():
    assert compute_returns([1, 1, 1], 0.5) == [1.75, 1.5, 1.0]


def test_policy_net_shape_and_probs():
    net = PolicyNet()
    state = torch.zeros(4)
    logits = net(state)
    assert logits.shape == (2,)
    probs = torch.softmax(logits, dim=-1)
    assert torch.isclose(probs.sum(), torch.tensor(1.0))


def test_random_policy_baseline():
    env = gym.make("CartPole-v1")
    env.action_space.seed(0)
    rewards = []
    for i in range(20):
        _, _ = env.reset(seed=0 if i == 0 else None)
        done = False
        total = 0.0
        while not done:
            action = env.action_space.sample()
            _, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += reward
        rewards.append(total)
    env.close()
    mean_reward = float(np.mean(rewards))
    assert 15.0 <= mean_reward <= 30.0, f"Unexpected random mean reward: {mean_reward}"


def test_reproducibility():
    r1 = train(seed=0, episodes=50)
    r2 = train(seed=0, episodes=50)
    assert r1 == r2


if __name__ == "__main__":
    test_compute_returns()
    test_policy_net_shape_and_probs()
    test_random_policy_baseline()
    test_reproducibility()
    print("All tests passed.")
