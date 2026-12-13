"""CartPole 单项改进对照。每个训练 seed 独立训练，统一用最终模型评估。"""

import argparse
import csv
import hashlib
import json
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from time import perf_counter

import gymnasium
import matplotlib
import numpy as np
import torch

from . import train
from .evaluate import evaluate

DEFAULT_SEEDS = [42, 2042, 4042]
EVAL_SEED = 10000
EVAL_EPISODES = 20
RESULTS = Path(__file__).resolve().parent / "results"


def configuration(seeds):
    return {
        "seeds": list(seeds), "algorithms": list(train.ALGORITHMS),
        "env": "CartPole-v1", "device": train.DEVICE, "torch_threads": 1,
        "episodes": train.NUM_EPISODES, "stop_avg100": train.SOLVED_AVG,
        "reset_seed": "seed + episode (1-based)", "hidden": [128, 128],
        "optimizer": "Adam", "loss": "SmoothL1", "lr": train.LR, "gamma": train.GAMMA,
        "capacity": train.BUFFER_CAPACITY, "batch": train.BATCH_SIZE,
        "learning_starts": train.LEARNING_STARTS, "target_steps": train.TARGET_UPDATE_FREQ,
        "epsilon": [train.EPSILON_START, train.EPSILON_END, train.EPSILON_DECAY_STEPS],
        "per": {**train.PER_BUFFER, **train.PER_AGENT},
        "eval_seed": EVAL_SEED, "eval_episodes": EVAL_EPISODES, "checkpoint": "final",
        "python": platform.python_version(), "torch": str(torch.__version__),
        "numpy": np.__version__, "gymnasium": gymnasium.__version__,
        "matplotlib": matplotlib.__version__,
    }


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def artifact_hashes(folder, algo):
    _, model, curve, _ = train.ALGORITHMS[algo]
    files = [model, curve, "training.csv", "evaluation.csv", "config.json"]
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in files}


def completed(folder, config):
    # 仅在评估和文件写入全部成功后才会有 complete.json。
    try:
        marker = read_json(folder / "complete.json")
        return (isinstance(marker, dict) and "training_seconds" in marker
                and read_json(folder / "config.json") == config
                and marker["sha256"] == artifact_hashes(folder, config["algo"]))
    except (FileNotFoundError, KeyError, ValueError):
        return False


def run_one(root, algo, seed, config):
    torch.set_num_threads(1)
    train.plt.switch_backend("Agg")
    network = "dueling" if algo == "dueling" else "standard"
    config = dict(config, algo=algo, seed=seed, network=network)
    base = root / algo / f"seed_{seed}"
    folder = base
    attempt = 1
    while folder.exists():
        if completed(folder, config):
            print(f"Verified {folder}", flush=True)
            return folder
        attempt += 1
        folder = base.with_name(f"{base.name}_retry{attempt}")

    folder.mkdir(parents=True)
    write_json(folder / "config.json", config)
    print(f"Training {folder}", flush=True)
    with (folder / "training.csv").open("x", newline="", encoding="utf-8") as file:
        writer = None

        def log_episode(row):
            nonlocal writer
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            file.flush()

        start = perf_counter()
        model, _ = train.main(algo, config["episodes"], seed, output_dir=folder,
                              show_plot=False, on_episode=log_episode)
        seconds = perf_counter() - start

    # evaluate 使用严格的 state_dict 加载，缺任一分支都会在统计前失败。
    returns = evaluate(model, EVAL_EPISODES, EVAL_SEED, network)
    if len(returns) != EVAL_EPISODES or not np.isfinite(returns).all():
        raise ValueError(f"Incomplete evaluation: {folder}")
    write_csv(folder / "evaluation.csv", [
        {"episode": i + 1, "reset_seed": EVAL_SEED + i, "reward": reward}
        for i, reward in enumerate(returns)
    ])
    write_json(folder / "complete.json", {
        "training_seconds": seconds, "sha256": artifact_hashes(folder, algo)
    })
    print(f"Finished {algo} seed={seed}, eval mean={np.mean(returns):.2f}", flush=True)
    return folder


def summarize(folder):
    config = read_json(folder / "config.json")
    history = read_csv(folder / "training.csv")
    avg = [float(r["avg100"]) for r in history if r["avg100"]]
    rewards = [float(r["reward"]) for r in read_csv(folder / "evaluation.csv")]
    return {
        "algo": config["algo"], "seed": config["seed"],
        "episodes": len(history), "steps": int(history[-1]["steps"]),
        "final_avg100": avg[-1] if avg else None, "best_avg100": max(avg, default=None),
        "solved": bool(avg and avg[-1] >= config["stop_avg100"]),
        "eval_mean": np.mean(rewards), "eval_std": np.std(rewards),
        "eval_min": min(rewards), "eval_max": max(rewards),
        "training_seconds": read_json(folder / "complete.json")["training_seconds"],
        "directory": f"{folder.parent.name}/{folder.name}",
    }


def aggregate(rows):
    result = []
    for algo in train.ALGORITHMS:
        runs = [row for row in rows if row["algo"] == algo]
        means = [row["eval_mean"] for row in runs]
        result.append({
            "algo": algo, "seeds": len(runs), "solved": sum(row["solved"] for row in runs),
            "mean_steps": np.mean([row["steps"] for row in runs]),
            "eval_mean": np.mean(means), "seed_std": np.std(means),
        })
    return result


def main(seeds=None, resume=None, workers=4):
    if workers < 1:
        raise ValueError("workers must be positive")
    if resume is not None:
        root = Path(resume).resolve()
        saved = read_json(root / "config.json")
        if seeds is None:
            seeds = saved["seeds"]
        if configuration(seeds) != saved:
            raise ValueError("Experiment settings differ from the saved configuration")
    else:
        seeds = DEFAULT_SEEDS if seeds is None else seeds
        root = RESULTS / f"comparison_{datetime.now():%Y%m%d_%H%M%S_%f}"
    if not seeds or min(seeds) < 0 or max(seeds) >= 2**32 or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct seeds in [0, 2**32)")
    config = configuration(seeds)
    if resume is None:
        root.mkdir(parents=True)
        write_json(root / "config.json", config)
    print(f"Comparison: {root}", flush=True)

    # 先验证修复后的 Dueling，再启动隔离随机数状态的其余进程。
    first = ("dueling", seeds[0])
    folders = {first: run_one(root, *first, config)}
    jobs = [(a, s) for a in train.ALGORITHMS for s in seeds if (a, s) != first]
    if workers == 1:
        for job in jobs:
            folders[job] = run_one(root, *job, config)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            futures = {pool.submit(run_one, root, *job, config): job for job in jobs}
            for future in as_completed(futures):
                folders[futures[future]] = future.result()
    rows = [summarize(folders[a, s]) for a in train.ALGORITHMS for s in seeds]
    report(root, rows)
    return root


COLORS = ["#1b65ae", "#07856b", "#94449f", "#c85918"]


def plot_curves(root, rows, path):
    plt = train.plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharey=True, layout="constrained")
    fig.suptitle("CartPole-v1   /   Training return over the last 100 episodes", weight="bold")
    for ax, algo, color in zip(axes.flat, train.ALGORITHMS, COLORS):
        runs = [r for r in rows if r["algo"] == algo]
        histories = [read_csv(root / r["directory"] / "training.csv") for r in runs]
        length = max(map(len, histories))
        # 只对仍在训练且有完整窗口的 seed 统计，提前停止后不填充回报。
        values = np.full((len(runs), length), np.nan)
        for i, history in enumerate(histories):
            values[i, :len(history)] = [float(r["avg100"] or "nan") for r in history]
        n = np.isfinite(values).sum(axis=0)
        x = np.arange(1, length + 1)[n > 0]
        if x.size:
            mean = np.nanmean(values[:, n > 0], axis=0)
            std = np.nanstd(values[:, n > 0], axis=0)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=.16)
            ax.plot(x, mean, color=color, lw=2)
            for j in np.flatnonzero(np.diff(n, prepend=0)):
                if n[j]:
                    ax.axvline(j + 1, color=color, ls=":", lw=.8)
                    ax.text(j + 1, 515, f" n={n[j]}", color=color, fontsize=8)
        ax.axhline(train.SOLVED_AVG, color="#697784", ls="--", lw=1)
        ax.set(title=train.ALGORITHMS[algo][3], ylim=(0, 550), xlim=(0, train.NUM_EPISODES))
        ax.grid(alpha=.17)
    fig.supxlabel("Episode    /    Shading: ±1 seed SD    /    n: active seeds    /    Dashed: 475")
    fig.supylabel("Avg100")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_metrics(rows, stats, path):
    plt = train.plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), layout="constrained")
    fig.suptitle("CartPole-v1   /   Final checkpoints and training cost", weight="bold")
    panels = [
        ("eval_mean", f"Greedy return ({EVAL_EPISODES} episodes)"),
        ("best_avg100", f"Peak Avg100  /  Runs ≥ {train.SOLVED_AVG}"),
        ("steps", "Environment steps"),
    ]
    for ax, (key, label) in zip(axes, panels):
        for i, (stat, color) in enumerate(zip(stats, COLORS)):
            runs = [r for r in rows if r["algo"] == stat["algo"]]
            if key == "best_avg100":
                ax.text(i, 525, f"{stat['solved']}/{len(runs)}", ha="center", color=color)
            values = [r[key] for r in runs if r[key] is not None]
            if not values:
                continue
            mean = np.mean(values)
            ax.bar(i, mean, color=color, width=.65, alpha=.18)
            ax.hlines(mean, i - .3, i + .3, color=color, lw=2)
            for j, row in enumerate(runs):
                if row[key] is None:
                    continue
                dx = .42 * (j - (len(runs) - 1) / 2) / max(len(runs) - 1, 1)
                ax.scatter(i + dx, row[key], marker="os^D"[j % 4], color=color,
                           edgecolors="white", s=60, zorder=3)
        ax.set_xticks(range(4), ["DQN", "Double", "Dueling", "PER"])
        ax.set_title(label, fontsize=11)
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylim(0, 535)
    axes[1].axhline(train.SOLVED_AVG, color="#697784", ls="--", lw=1)
    axes[1].set_ylim(0, 565)
    labels = [f"seed {r['seed']}" for r in rows if r["algo"] == stats[0]["algo"]]
    handles = [plt.Line2D([], [], marker="os^D"[j % 4], ls="", color="#334455")
               for j in range(len(labels))]
    fig.legend(handles, labels, loc="outside lower center", ncols=min(6, len(labels)),
               frameon=False, title="Bars show means across training seeds")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def report(root, rows):
    # 已有报告不覆写。修复缺失组合后，为新汇总保留独立版本。
    files = ["summary.csv", "aggregate.csv", "comparison.png", "training.png"]
    output = root
    for previous in [root, *root.glob("report_*/")]:
        try:
            if read_json(previous / "report.json") == rows and all(
                (previous / name).is_file() for name in files
            ):
                print(f"Verified report: {previous}")
                return
        except (FileNotFoundError, ValueError):
            continue
    if any((root / name).exists() for name in [*files, "report.json"]):
        output = root / f"report_{datetime.now():%Y%m%d_%H%M%S_%f}"
        output.mkdir()
    stats = aggregate(rows)
    write_csv(output / "summary.csv", rows)
    write_csv(output / "aggregate.csv", stats)
    plot_curves(root, rows, output / "training.png")
    plot_metrics(rows, stats, output / "comparison.png")
    write_json(output / "report.json", rows)
    print(f"Report: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--resume", type=Path, help="Existing comparison directory")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(args.seeds, args.resume, args.workers)
