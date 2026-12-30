"""Evaluate trained agents (v1 and v2) + random baselines on the same held-out puzzles.

    python evaluate.py [--episodes 200] [--kaggle data/sudoku.csv]
Writes results/eval.csv, results/success_vs_blanks.png, results/learning_curves.png

Each agent is evaluated in the env version it was trained in (v1: an illegal move costs a step,
v2: an illegal move ends the episode). The baselines are evaluated in v1, the more forgiving one.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import DQN, PPO
from sudoku_rl.env import SudokuEnv, forced_moves
from sudoku_rl.puzzles import make_puzzle, load_kaggle_csv

LEVELS = [5, 10, 15, 20, 25, 30, 35, 40, 45]
ALGOS = ("dqn", "ppo", "maskable_ppo")
NAMES = {"dqn": "DQN", "ppo": "PPO", "maskable_ppo": "MaskablePPO",
         "random": "Random", "masked_random": "Random (legal moves)",
         "singles": "Heuristic: forced moves first"}
COLORS = {"dqn": "#2a78d6", "ppo": "#e0812b", "maskable_ppo": "#2e9e6b",
          "random": "#9aa0a6", "masked_random": "#5f6368", "singles": "#8a5cc2"}


def load_model(algo, version):
    p = f"results/{version}/{algo}/model.zip"
    if not os.path.exists(p):
        return None
    if algo == "maskable_ppo":
        from sb3_contrib import MaskablePPO
        custom = {}
        if version != "v1":
            from sudoku_rl.policies import legality_maskable_policy
            custom = {"policy_class": legality_maskable_policy()}
        return MaskablePPO.load(p, device="cpu", custom_objects=custom)
    return {"dqn": DQN, "ppo": PPO}[algo].load(p, device="cpu")


def act(key, model, env, obs, rng):
    if key == "random": return rng.integers(729)
    if key == "masked_random": return rng.choice(np.flatnonzero(env.action_masks()))
    if key == "singles":  # non-learning reference: play a naked/hidden single if any, else guess
        f = forced_moves(env._cand).reshape(-1)
        return rng.choice(np.flatnonzero(f) if f.any() else np.flatnonzero(env.action_masks()))
    if key == "maskable_ppo":
        return model.predict(obs, deterministic=True, action_masks=env.action_masks())[0]
    return model.predict(obs, deterministic=True)[0]


def run(key, model, version, puzzles, seed=0):
    env, rng = SudokuEnv(version=version), np.random.default_rng(seed)
    env.explore_prob = 0.0
    succ, fill, illegal = [], [], []
    for pz in puzzles:
        obs, _ = env.reset(options={"puzzle": pz}); done = False
        while not done:
            obs, _, te, tr, info = env.step(act(key, model, env, obs, rng)); done = te or tr
        succ.append(info["is_success"]); fill.append(info["filled"] / info["blanks"]); illegal.append(info["illegal"])
    return np.mean(succ), np.mean(fill), np.mean(illegal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--kaggle", default=None)
    a = ap.parse_args()

    players = [(k, v, load_model(k, v)) for v in ("v1", "v2", "v3") for k in ALGOS]
    players = [p for p in players if p[2] is not None]
    players += [("random", "v1", None), ("masked_random", "v1", None), ("singles", "v1", None)]

    rng = np.random.default_rng(12345)  # same held-out test puzzles for every player
    sets = {str(b): [make_puzzle(rng, b) for _ in range(a.episodes)] for b in LEVELS}
    if a.kaggle:
        sets["kaggle"] = load_kaggle_csv(a.kaggle)[-a.episodes:]  # last rows, never used for training
    rows = []
    for key, version, model in players:
        for lvl, pzs in sets.items():
            s, f, il = run(key, model, version, pzs)
            label = NAMES[key] if key in ("random", "masked_random", "singles") else f"{NAMES[key]} ({version})"
            rows.append(dict(agent=label, key=key, version=version, blanks=lvl,
                             success=s, fill_ratio=f, illegal_per_ep=il))
            print(f"{label:24s} blanks={lvl:>6s} success={s:.3f} fill={f:.3f} illegal={il:.2f}", flush=True)
    df = pd.DataFrame(rows); df.to_csv("results/eval.csv", index=False)

    # success vs difficulty: v1 dotted, v2 solid, baselines dashed grey
    fig, ax = plt.subplots(figsize=(9, 5))
    for (key, version), g in df[df.blanks != "kaggle"].groupby(["key", "version"], sort=False):
        ls = "--" if key in ("random", "masked_random", "singles") else {"v1": ":", "v2": "-.", "v3": "-"}[version]
        ax.plot(g.blanks.astype(int), g.success * 100, marker="o", ms=4, ls=ls,
                color=COLORS[key], label=g.agent.iloc[0])
    ax.set(xlabel="Number of blank cells", ylabel="Solved (%)",
           title="Success rate on 200 held-out puzzles per level", ylim=(-2, 102))
    ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=9); fig.tight_layout()
    fig.savefig("results/success_vs_blanks.png", dpi=150)

    # training curves: curriculum level and illegal moves, v1 vs v2
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for version in ("v1", "v2", "v3"):
        for key in ALGOS:
            p = f"results/{version}/{key}/curriculum.csv"
            if not os.path.exists(p): continue
            c = pd.read_csv(p)
            kw = dict(color=COLORS[key], ls={"v1": ":", "v2": "-.", "v3": "-"}[version], label=f"{NAMES[key]} ({version})")
            axs[0].plot(c.timesteps, c.level, **kw)
            axs[1].plot(c.timesteps, c.success * 100, **kw)
    axs[0].set(xlabel="Timesteps", ylabel="Blanks", title="Curriculum level reached during training")
    axs[1].set(xlabel="Timesteps", ylabel="Solved (%)", title="Training success rate at the current level")
    for ax in axs: ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig("results/learning_curves.png", dpi=150)


if __name__ == "__main__":
    main()
