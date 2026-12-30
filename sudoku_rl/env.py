"""Gymnasium Sudoku environment.

Observation : 9x9x10 one-hot board (channel 0 = empty, 1..9 = digit), flattened to 810 floats.
Action      : Discrete(729): cell = a // 9, digit = a % 9 + 1.
Masks       : action_masks() returns the moves the Sudoku *rules* allow (empty cell, digit not
              already in that row/column/box). It never reveals the solution.
Reward      : +0.1 legal placement, -0.2 illegal move (board unchanged),
              -1 dead end (some empty cell has no legal digit left) -> terminate,
              +1 solved -> terminate. Truncated after max_steps_factor * blanks steps.
Any rule-valid completed grid counts as solved, so the agent is never told the answer.

Versions (see README): v1 as above. v2: + 729 legality bits in the observation, and an illegal
move gives -1 and ends the episode. v3: v2 + 729 "forced move" bits in the observation (naked and
hidden singles, the moves Sudoku logic proves correct), and the reward pays +0.2 for a forced move
and 0 for a legal guess.
"""
from __future__ import annotations
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from .puzzles import make_puzzle

_R, _C = np.divmod(np.arange(81), 9)
BOX = (_R // 3) * 3 + _C // 3


def candidates(board: np.ndarray) -> np.ndarray:
    """bool[81, 9]: True if digit d+1 can legally go in empty cell c."""
    flat = board.reshape(-1)
    onehot = np.zeros((81, 10), dtype=bool)
    onehot[np.arange(81), flat] = True
    d = onehot[:, 1:]
    row_has = np.zeros((9, 9), bool); np.logical_or.at(row_has, _R, d)
    col_has = np.zeros((9, 9), bool); np.logical_or.at(col_has, _C, d)
    box_has = np.zeros((9, 9), bool); np.logical_or.at(box_has, BOX, d)
    used = row_has[_R] | col_has[_C] | box_has[BOX]
    return (~used) & (flat == 0)[:, None]


def forced_moves(cand: np.ndarray) -> np.ndarray:
    """bool[81, 9]: moves logically forced on the current board.
    Naked single : the cell has exactly one candidate digit.
    Hidden single: the digit has exactly one possible cell in some row, column or box."""
    naked = cand & (cand.sum(axis=1) == 1)[:, None]
    hidden = np.zeros_like(cand)
    for unit in (_R, _C, BOX):
        count = np.zeros((9, 9), dtype=np.int64)
        np.add.at(count, unit, cand.astype(np.int64))
        hidden |= cand & (count[unit] == 1)
    return naked | hidden


class SudokuEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, blanks=10, puzzles=None, max_steps_factor=3, render_mode=None, version="v1"):
        """blanks: int, or (lo, hi) range sampled each episode (ignored if `puzzles` is given).
        puzzles: optional list of (quiz, solution) pairs to sample from.
        version: "v1" = board-only observation, illegal move costs -0.2 and the episode goes on.
                 "v2" = observation also holds the 729 rule-legality bits (same info as the mask),
                        and an illegal move costs -1 and ends the episode."""
        super().__init__()
        assert version in ("v1", "v2", "v3")
        self.blanks, self.puzzles, self.version = blanks, puzzles, version
        self.max_steps_factor, self.render_mode = max_steps_factor, render_mode
        # v2 training aid: harder boards have many more legal moves (≈12% of actions at 30 blanks
        # vs ≈0.4% at 3), so mixing some in gives on-policy learners legal moves to learn from.
        self.explore_prob, self.explore_max = (0.25, 45) if version != "v1" else (0.0, 45)
        n_obs = {"v1": 810, "v2": 810 + 729, "v3": 810 + 2 * 729}[version]
        self.observation_space = spaces.Box(0, 1, shape=(n_obs,), dtype=np.float32)
        self.action_space = spaces.Discrete(729)

    def set_blanks(self, blanks):
        """Curriculum hook, called through VecEnv.env_method."""
        self.blanks = blanks

    def _obs(self):
        o = np.zeros((81, 10), dtype=np.float32)
        o[np.arange(81), self.board.reshape(-1)] = 1.0
        o = o.reshape(-1)
        if self.version in ("v2", "v3"):
            o = np.concatenate([o, self._cand.reshape(-1).astype(np.float32)])
        if self.version == "v3":
            o = np.concatenate([o, forced_moves(self._cand).reshape(-1).astype(np.float32)])
        return o

    def action_masks(self) -> np.ndarray:
        m = self._cand.reshape(-1)
        return m if m.any() else np.ones(729, dtype=bool)  # never return an all-False mask

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "puzzle" in options:
            quiz, sol = options["puzzle"]
        elif self.puzzles is not None:
            quiz, sol = self.puzzles[self.np_random.integers(len(self.puzzles))]
        else:
            b = self.blanks
            n = int(self.np_random.integers(b[0], b[1] + 1)) if isinstance(b, (tuple, list)) else int(b)
            if self.np_random.random() < self.explore_prob:   # "exploration episode" on a harder board
                n = int(self.np_random.integers(n, self.explore_max + 1))
            quiz, sol = make_puzzle(self.np_random, n)
        self.board = np.array(quiz, dtype=np.int64).copy()
        self.solution = np.array(sol)
        self.n_blanks = int((self.board == 0).sum())
        self.max_steps = max(1, self.max_steps_factor * self.n_blanks)
        self.steps, self.illegal, self.forced = 0, 0, 0
        self._cand = candidates(self.board)
        return self._obs(), {"blanks": self.n_blanks}

    def step(self, action):
        cell, d = divmod(int(action), 9)
        self.steps += 1
        terminated = False
        if self._cand[cell, d]:
            if self.version == "v3":
                was_forced = forced_moves(self._cand)[cell, d]
                reward = 0.2 if was_forced else 0.0
                self.forced += int(was_forced)
            else:
                reward = 0.1
            self.board.flat[cell] = d + 1
            self._cand = candidates(self.board)
            empty = self.board.reshape(-1) == 0
            if not empty.any():
                reward, terminated = 1.0, True                      # solved
            elif not self._cand[empty].any(axis=1).all():
                reward, terminated = -1.0, True                     # dead end
        else:
            self.illegal += 1
            if self.version != "v1":
                reward, terminated = -1.0, True                     # illegal move ends episode
            else:
                reward = -0.2
        truncated = (not terminated) and self.steps >= self.max_steps
        solved = terminated and reward == 1.0
        info = {"is_success": solved, "illegal": self.illegal, "blanks": self.n_blanks,
                "filled": self.n_blanks - int((self.board == 0).sum()), "forced": self.forced}
        return self._obs(), reward, terminated, truncated, info

    def render(self):
        out = []
        for r in range(9):
            cells = [str(v) if v else "." for v in self.board[r]]
            out.append(" ".join(cells[0:3]) + " | " + " ".join(cells[3:6]) + " | " + " ".join(cells[6:9]))
            if r in (2, 5):
                out.append("------+-------+------")
        return "\n".join(out)
