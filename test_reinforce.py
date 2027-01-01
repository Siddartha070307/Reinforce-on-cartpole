import gymnasium as gym
import numpy as np
import torch

from policy import PolicyNet
from reinforce import compute_returns, normalize_returns, train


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
    for variant in ("plain", "normalized"):
        r1 = train(seed=0, episodes=50, variant=variant)
        r2 = train(seed=0, episodes=50, variant=variant)
        assert r1 == r2, f"Reproducibility failed for {variant}"


def test_normalized_returns():
    g = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    norm_g = normalize_returns(g)
    assert torch.isclose(norm_g.mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(norm_g.std(), torch.tensor(1.0), atol=1e-6)
    single = torch.tensor([42.0])
    assert torch.equal(normalize_returns(single), single)


if __name__ == "__main__":
    test_compute_returns()
    test_policy_net_shape_and_probs()
    test_random_policy_baseline()
    test_reproducibility()
    test_normalized_returns()
    print("All tests passed.")
