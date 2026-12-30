"""Puzzle sources: a fast random generator, plus a loader for the Kaggle
`bryanpark/sudoku` CSV (columns: quizzes, solutions; 81-char strings, 0 = blank)."""
from __future__ import annotations
import numpy as np
import pandas as pd


def random_solution(rng: np.random.Generator) -> np.ndarray:
    """Random valid 9x9 grid by shuffling a canonical pattern (rows within bands,
    bands, columns within stacks, stacks, and relabelling digits)."""
    def shuffled_groups():
        groups = rng.permutation(3)
        return np.concatenate([g * 3 + rng.permutation(3) for g in groups])
    rows, cols = shuffled_groups(), shuffled_groups()
    digits = rng.permutation(9) + 1
    r, c = np.meshgrid(rows, cols, indexing="ij")
    pattern = (3 * (r % 3) + r // 3 + c) % 9
    return digits[pattern].astype(np.int8)


def make_puzzle(rng: np.random.Generator, n_blanks: int):
    sol = random_solution(rng)
    quiz = sol.copy().reshape(-1)
    quiz[rng.choice(81, size=n_blanks, replace=False)] = 0
    return quiz.reshape(9, 9), sol


def load_kaggle_csv(path: str, n: int | None = None):
    """Return a list of (quiz, solution) 9x9 int8 arrays from the Kaggle CSV."""
    df = pd.read_csv(path, nrows=n, dtype=str)
    def to_grid(s):
        return (np.frombuffer(s.encode(), dtype=np.uint8).astype(np.int8) - 48).reshape(9, 9)
    return [(to_grid(q), to_grid(s)) for q, s in zip(df["quizzes"], df["solutions"])]


def with_blanks(quiz: np.ndarray, sol: np.ndarray, n_blanks: int, rng: np.random.Generator):
    """Re-fill a real puzzle from its solution so only `n_blanks` of its original
    empty cells stay empty (curriculum levels below the native ~47 blanks)."""
    empty = np.flatnonzero(quiz.reshape(-1) == 0)
    keep = rng.choice(empty, size=min(n_blanks, len(empty)), replace=False)
    q = sol.copy().reshape(-1)
    q[keep] = 0
    return q.reshape(9, 9), sol
