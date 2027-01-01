import os
import tempfile

import gymnasium as gym
import numpy as np
import torch

from multiseed import run_multiseed
from policy import PolicyNet, ValueNet
from reinforce import (
    VALID_VARIANTS,
    compute_mean_advantage,
    compute_returns,
    compute_value_advantage,
    episode_losses,
    normalize_returns,
    train,
)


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


def test_normalized_returns():
    g = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    norm_g = normalize_returns(g)
    assert torch.isclose(norm_g.mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(norm_g.std(), torch.tensor(1.0), atol=1e-6)
    single = torch.tensor([42.0])
    assert torch.equal(normalize_returns(single), single)


def test_mean_baseline_advantage():
    g = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    adv = compute_mean_advantage(g)
    assert torch.isclose(adv.sum(), torch.tensor(0.0), atol=1e-5)


def test_value_baseline_advantage_detached():
    value_net = ValueNet()
    states = torch.randn(5, 4)
    returns_t = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    values = value_net(states).squeeze(-1)
    adv = compute_value_advantage(returns_t, values)
    assert adv.requires_grad is False


def test_value_baseline_gradient_isolation():
    policy = PolicyNet()
    value_net = ValueNet()
    states = torch.randn(4, 4)
    log_probs = [policy.act(s)[1] for s in states]
    returns_t = torch.tensor([3.0, 2.0, 1.0, 0.5])

    policy_loss, value_loss = episode_losses("value_baseline", log_probs, returns_t, states, value_net)
    assert value_loss is not None

    policy_loss.backward()
    for p in value_net.parameters():
        assert p.grad is None

    value_loss.backward()
    for p in value_net.parameters():
        assert p.grad is not None


def test_non_value_variants_never_construct_value_net():
    orig_init = ValueNet.__init__
    calls = 0

    def counting_init(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_init(self, *args, **kwargs)

    policy = PolicyNet()
    states = torch.randn(3, 4)
    log_probs = [policy.act(s)[1] for s in states]
    returns_t = torch.tensor([3.0, 2.0, 1.0])

    for variant in ("plain", "normalized", "mean_baseline"):
        _, vloss = episode_losses(variant, log_probs, returns_t, None, None)
        assert vloss is None

    ValueNet.__init__ = counting_init
    try:
        for variant in ("plain", "normalized", "mean_baseline"):
            train(seed=0, episodes=20, variant=variant)
    finally:
        ValueNet.__init__ = orig_init

    assert calls == 0, f"Expected 0 ValueNet constructions, got {calls}"


def test_reproducibility():
    for variant in VALID_VARIANTS:
        r1 = train(seed=0, episodes=50, variant=variant)
        r2 = train(seed=0, episodes=50, variant=variant)
        assert r1 == r2, f"Reproducibility failed for {variant}"


def test_variant_episode1_and_divergence():
    runs = {v: train(seed=0, episodes=50, variant=v) for v in VALID_VARIANTS}
    ep1 = runs["plain"][0]
    for v in VALID_VARIANTS:
        assert runs[v][0] == ep1, f"Episode 1 differed for {v}"
    for v in ("normalized", "mean_baseline", "value_baseline"):
        assert runs[v] != runs["plain"], f"Expected {v} to diverge from plain"


def test_multiseed_equality_and_isolation():
    before_results = set(os.listdir("results")) if os.path.exists("results") else set()
    before_ms = (
        set(os.listdir(os.path.join("results", "multiseed")))
        if os.path.exists(os.path.join("results", "multiseed"))
        else set()
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = os.path.join(tmpdir, "results")
        fig_dir = os.path.join(tmpdir, "figures")
        ms_rewards = run_multiseed(
            variant="normalized",
            seeds=2,
            episodes=30,
            workers=1,
            out_dir=out_dir,
            fig_dir=fig_dir,
        )
        for k in range(2):
            expected = train(seed=k, episodes=30, variant="normalized")
            assert ms_rewards[k] == expected
            assert os.path.exists(os.path.join(out_dir, f"normalized_seed{k}.json"))
        assert os.path.exists(os.path.join(fig_dir, "multiseed_normalized.png"))

    after_results = set(os.listdir("results")) if os.path.exists("results") else set()
    after_ms = (
        set(os.listdir(os.path.join("results", "multiseed")))
        if os.path.exists(os.path.join("results", "multiseed"))
        else set()
    )
    assert before_results == after_results
    assert before_ms == after_ms


def test_rng_isolation_value_baseline():
    orig_act = PolicyNet.act
    recorded = []

    def recording_act(self, state):
        action, log_prob = orig_act(self, state)
        recorded.append(action)
        return action, log_prob

    PolicyNet.act = recording_act
    try:
        recorded.clear()
        train(seed=0, episodes=1, variant="plain")
        plain_actions = list(recorded[:5])

        recorded.clear()
        train(seed=0, episodes=1, variant="value_baseline")
        value_actions = list(recorded[:5])
    finally:
        PolicyNet.act = orig_act

    assert len(plain_actions) == 5
    assert plain_actions == value_actions


if __name__ == "__main__":
    test_compute_returns()
    test_policy_net_shape_and_probs()
    test_random_policy_baseline()
    test_normalized_returns()
    test_mean_baseline_advantage()
    test_value_baseline_advantage_detached()
    test_value_baseline_gradient_isolation()
    test_non_value_variants_never_construct_value_net()
    test_reproducibility()
    test_variant_episode1_and_divergence()
    test_multiseed_equality_and_isolation()
    test_rng_isolation_value_baseline()
    print("All tests passed.")
