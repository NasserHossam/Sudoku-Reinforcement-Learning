"""Evaluate every trained agent and baseline on real puzzles from the Kaggle dataset
bryanpark/sudoku (1M puzzles, ~47 blanks each, with solutions).

    python evaluate_kaggle.py [--csv data/sudoku.csv] [--n 1000]

Uses the LAST n rows of the CSV (never used for anything else). Puzzles are played exactly as
published, with all their blanks. Writes results/eval_kaggle.csv and results/kaggle_success.png.
"""
import argparse, os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluate import ALGOS, NAMES, COLORS, load_model, run


def tail_rows(path, n):
    """Read only the last n rows of the 1M-row CSV (fast: skips the rest)."""
    total = sum(1 for _ in open(path, "rb")) - 1
    df = pd.read_csv(path, skiprows=range(1, total - n + 1), dtype=str)
    grid = lambda s: (np.frombuffer(s.encode(), dtype=np.uint8).astype(np.int8) - 48).reshape(9, 9)
    return [(grid(q), grid(s)) for q, s in zip(df["quizzes"], df["solutions"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/sudoku.csv")
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()

    puzzles = tail_rows(a.csv, a.n)
    blanks = np.array([(q == 0).sum() for q, _ in puzzles])
    print(f"{len(puzzles)} Kaggle puzzles, blanks: mean {blanks.mean():.1f}, "
          f"min {blanks.min()}, max {blanks.max()}", flush=True)

    players = [(k, v, load_model(k, v)) for v in ("v1", "v2", "v3") for k in ALGOS]
    players = [p for p in players if p[2] is not None]
    players += [("random", "v1", None), ("masked_random", "v1", None), ("singles", "v1", None)]

    rows = []
    for key, version, model in players:
        t = time.time()
        s, f, il = run(key, model, version, puzzles)
        label = NAMES[key] if key in ("random", "masked_random", "singles") else f"{NAMES[key]} ({version})"
        rows.append(dict(agent=label, key=key, version=version, puzzles=len(puzzles),
                         mean_blanks=round(blanks.mean(), 1), success=s, fill_ratio=f, illegal_per_ep=il))
        print(f"{label:30s} solved {100 * s:5.1f}%  filled {100 * f:5.1f}%  illegal/ep {il:5.2f}  "
              f"({time.time() - t:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/eval_kaggle.csv", index=False)

    d = df.sort_values("success")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(d.agent, d.success * 100, color=[COLORS[k] for k in d.key])
    for i, s in enumerate(d.success):
        ax.text(s * 100 + 1, i, f"{100 * s:.1f}%", va="center", fontsize=9)
    ax.set(xlabel="Solved (%)", xlim=(0, 110),
           title=f"Kaggle bryanpark/sudoku: {len(puzzles)} real puzzles (~{blanks.mean():.0f} blanks)")
    ax.grid(axis="x", alpha=.3); fig.tight_layout()
    fig.savefig("results/kaggle_success.png", dpi=150)


if __name__ == "__main__":
    main()
