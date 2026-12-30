"""Sanity checks: generator validity, Gymnasium API compliance, random baselines."""
import time
import numpy as np
from gymnasium.utils.env_checker import check_env
from sudoku_rl.env import SudokuEnv
from sudoku_rl.puzzles import random_solution

rng = np.random.default_rng(0)
for _ in range(200):
    s = random_solution(rng)
    assert all(len(set(s[i])) == 9 and len(set(s[:, i])) == 9 for i in range(9))
    assert all(len(set(s[r:r+3, c:c+3].ravel())) == 9 for r in (0, 3, 6) for c in (0, 3, 6))
print("generator ok")
check_env(SudokuEnv(blanks=20), skip_render_check=True)
print("check_env ok")

t = time.time()
for b in (5, 10, 20, 30, 40):
    res = {}
    for name, masked in (("random", False), ("masked-random", True)):
        env, wins = SudokuEnv(blanks=b), 0
        for ep in range(200):
            env.reset(seed=ep); done = False
            while not done:
                a = rng.choice(np.flatnonzero(env.action_masks())) if masked else rng.integers(729)
                _, _, te, tr, info = env.step(a); done = te or tr
            wins += info["is_success"]
        res[name] = wins / 200
    print(f"blanks {b:2d}: {res}")
print(f"{time.time() - t:.1f}s")
