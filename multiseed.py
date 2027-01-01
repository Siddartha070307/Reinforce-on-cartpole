import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from reinforce import train


VALID_VARIANTS = ("plain", "normalized", "mean_baseline", "value_baseline")


def _run_seed(args):
    seed, episodes, variant = args
    torch.set_num_threads(1)
    rewards = train(seed=seed, episodes=episodes, variant=variant)
    return seed, rewards


def moving_average(rewards, window=50):
    w = min(window, len(rewards))
    kernel = np.ones(w) / w
    return np.convolve(rewards, kernel, mode="valid"), np.arange(w, len(rewards) + 1)


def save_multiseed_plot(all_rewards, variant, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    mas = []
    x = None
    for seed, rewards in enumerate(all_rewards):
        ma, x = moving_average(rewards, window=50)
        mas.append(ma)
        ax.plot(x, ma, linewidth=1.0, alpha=0.5, label=f"Seed {seed}")

    mas_arr = np.array(mas)
    mean_ma = mas_arr.mean(axis=0)
    min_ma = mas_arr.min(axis=0)
    max_ma = mas_arr.max(axis=0)

    ax.fill_between(x, min_ma, max_ma, color="black", alpha=0.15, label="Min-Max")
    ax.plot(x, mean_ma, color="black", linewidth=2.5, label="Mean")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward (50-ep MA)")
    ax.set_title(f"REINFORCE ({variant}) across {len(all_rewards)} seeds")
    ax.legend(fontsize="small", ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_multiseed(
    variant,
    seeds=5,
    episodes=1000,
    workers=1,
    out_dir=os.path.join("results", "multiseed"),
    fig_dir="figures",
):
    if variant not in VALID_VARIANTS:
        raise ValueError(
            f"Unknown variant '{variant}'. Valid variants: {', '.join(VALID_VARIANTS)}"
        )

    t0 = time.perf_counter()
    tasks = [(k, episodes, variant) for k in range(seeds)]
    results = {}

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for seed, rewards in executor.map(_run_seed, tasks):
            results[seed] = rewards

    elapsed = time.perf_counter() - t0
    all_rewards = [results[k] for k in range(seeds)]

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    for k, rewards in enumerate(all_rewards):
        out_path = os.path.join(out_dir, f"{variant}_seed{k}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(rewards, f)

    fig_path = os.path.join(fig_dir, f"multiseed_{variant}.png")
    save_multiseed_plot(all_rewards, variant, fig_path)

    print(f"\n=== Summary: {variant} ({seeds} seeds, {episodes} episodes, {elapsed:.2f}s) ===")
    last100_means = []
    for k, rewards in enumerate(all_rewards):
        m = float(np.mean(rewards[-100:]))
        last100_means.append(m)
        print(f"Seed {k}: last-100 mean = {m:.2f}")

    mean_across = float(np.mean(last100_means))
    std_across = float(np.std(last100_means, ddof=1)) if len(last100_means) > 1 else 0.0
    print(f"Mean across seeds: {mean_across:.2f} | Std across seeds: {std_across:.2f}")

    return all_rewards


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, default="plain", choices=VALID_VARIANTS)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out-dir", type=str, default=os.path.join("results", "multiseed"))
    parser.add_argument("--fig-dir", type=str, default="figures")
    args = parser.parse_args()

    run_multiseed(
        variant=args.variant,
        seeds=args.seeds,
        episodes=args.episodes,
        workers=args.workers,
        out_dir=args.out_dir,
        fig_dir=args.fig_dir,
    )


if __name__ == "__main__":
    main()
