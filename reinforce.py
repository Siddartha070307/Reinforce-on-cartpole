import argparse
import json
import os

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from policy import PolicyNet, ValueNet

VALID_VARIANTS = ("plain", "normalized", "mean_baseline", "value_baseline")


def compute_returns(rewards, gamma):
    # Backward loop to compute return-to-go: G_t = r_t + gamma * G_{t+1}
    returns = []
    g = 0.0
    for r in reversed(rewards):
        g = r + gamma * g
        returns.append(g)
    returns.reverse()
    return returns


def normalize_returns(returns_t):
    if len(returns_t) > 1:
        return (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)
    return returns_t


def compute_mean_advantage(returns_t):
    return returns_t - returns_t.mean()


def compute_value_advantage(returns_t, values):
    return returns_t - values.detach()


def episode_losses(variant, log_probs, returns_t, states, value_net):
    value_loss = None
    if variant == "plain":
        weights = returns_t
    elif variant == "normalized":
        weights = normalize_returns(returns_t)
    elif variant == "mean_baseline":
        weights = compute_mean_advantage(returns_t)
    elif variant == "value_baseline":
        states_t = torch.stack(states) if isinstance(states, list) else states
        values = value_net(states_t).squeeze(-1)
        weights = compute_value_advantage(returns_t, values)
        value_loss = F.mse_loss(values, returns_t)
    else:
        raise ValueError(f"Unknown variant: {variant}")
    # REINFORCE policy gradient loss: -sum(log_prob_t * G_t)
    policy_loss = -(torch.stack(log_probs) * weights).sum()
    return policy_loss, value_loss


def train(seed, episodes=1000, gamma=0.99, lr=1e-2, variant="plain"):
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")

    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("CartPole-v1")
    policy = PolicyNet()
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    value_net = None
    value_optimizer = None
    if variant == "value_baseline":
        with torch.random.fork_rng():
            value_net = ValueNet()
        value_optimizer = torch.optim.Adam(value_net.parameters(), lr=1e-3)

    episode_rewards = []
    value_losses = []

    for episode in range(1, episodes + 1):
        if episode == 1:
            state, _ = env.reset(seed=seed)
        else:
            state, _ = env.reset()

        log_probs = []
        rewards = []
        states = []
        done = False

        while not done:
            if variant == "value_baseline":
                states.append(torch.as_tensor(state, dtype=torch.float32))
            action, log_prob = policy.act(state)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            log_probs.append(log_prob)
            rewards.append(reward)

        returns = compute_returns(rewards, gamma)
        returns_t = torch.tensor(returns, dtype=torch.float32)
        states_t = torch.stack(states) if variant == "value_baseline" else None
        policy_loss, value_loss = episode_losses(variant, log_probs, returns_t, states_t, value_net)

        optimizer.zero_grad()
        policy_loss.backward()
        optimizer.step()

        if value_loss is not None:
            value_optimizer.zero_grad()
            value_loss.backward()
            value_optimizer.step()
            value_losses.append(float(value_loss.item()))

        episode_rewards.append(float(sum(rewards)))

        if episode % 50 == 0:
            mean_50 = np.mean(episode_rewards[-50:])
            msg = f"Episode {episode:4d} | Mean reward (last 50): {mean_50:.2f}"
            if variant == "value_baseline":
                mean_vloss_50 = np.mean(value_losses[-50:])
                msg += f" | Mean value loss (last 50): {mean_vloss_50:.2f}"
            print(msg)

    env.close()
    return episode_rewards


def save_plot(rewards, seed, path):
    episodes = np.arange(1, len(rewards) + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(episodes, rewards, alpha=0.4, label="Episode reward")
    if len(rewards) >= 50:
        kernel = np.ones(50) / 50.0
        ma50 = np.convolve(rewards, kernel, mode="valid")
        ax.plot(episodes[49:], ma50, linewidth=2, label="50-episode moving avg")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title(f"REINFORCE on CartPole-v1 (seed={seed})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1000)
    args = parser.parse_args()

    rewards = train(seed=args.seed, episodes=args.episodes)

    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    results_path = os.path.join("results", f"reinforce_seed{args.seed}.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(rewards, f)

    figure_path = os.path.join("figures", f"reinforce_seed{args.seed}.png")
    save_plot(rewards, args.seed, figure_path)


if __name__ == "__main__":
    main()
