# Solving Sudoku with Deep Reinforcement Learning

Three DRL algorithms from Stable-Baselines3 (DQN, PPO, MaskablePPO) are trained on a custom
Gymnasium Sudoku environment and compared.

## 1. Environment search

Before writing an environment I looked for existing Gymnasium Sudoku implementations:

| Option | Why it was not used as-is |
|---|---|
| [`gymnasium-sudoku`](https://pypi.org/project/gymnasium-sudoku/) (`sudoku-v0`/`sudoku-v1`) | Action is `MultiDiscrete [row, col, value]`, which SB3's DQN does not support; no action masks; only 50 training boards. |

So `sudoku_rl/env.py` is a small custom env built to the Gymnasium API (it passes `gymnasium.utils.env_checker.check_env`):

| | |
|---|---|
| **Observation** | 9×9×10 one-hot board (empty + digits 1–9), flattened to 810 floats, plus extra features in v2/v3 (see below) |
| **Action** | `Discrete(729)`, where `cell = a // 9` and `digit = a % 9 + 1`. This works with all SB3 discrete algorithms. |
| **Action mask** | `env.action_masks()`: the moves the Sudoku **rules** allow (empty cell, digit not in its row/col/box). It never reveals the solution. |
| **Reward** | depends on the version (below) · −1 dead end (an empty cell has no legal digit left; episode ends) · +1 solved |
| **Episode limit** | 3 × number of blanks steps |

Any rule-valid completed grid counts as solved, so the agent never sees the answer key.

**Three environment versions.** Each version was a response to what the previous one showed:

| Version | Observation | Illegal move | Reward for a legal move |
|---|---|---|---|
| **v1** | board (810) | −0.2, board unchanged, play continues | +0.1 |
| **v2** | board + 729 *legality* bits (which moves the rules allow) | −1, episode ends | +0.1 |
| **v3** | v2 + 729 *forced-move* bits (naked singles: a cell with one candidate; hidden singles: a digit with one place in a row/column/box) | −1, episode ends | +0.2 if the move was forced, 0 for a guess |

All the extra bits come from the rules only, never from the solution. In v2/v3, 25% of training
episodes are "exploration" puzzles with up to 45 blanks, so the agent sees hard boards early.

**Policy skip connection (v2/v3).** The network output is
`MLP(obs) + α·legal_bits + γ·forced_bits`, where α and γ are learned scalars
(`sudoku_rl/policies.py`). This lets the agent learn "prefer legal / forced moves" through one
parameter each instead of having to rediscover it in 729 output units. The learned values say what
each agent relies on (table in §3).

**Data.** `sudoku_rl/puzzles.py` generates unlimited random valid grids by shuffling rows, bands,
columns, stacks and digits of a canonical grid, then blanks out *k* cells. It can also load the Kaggle
[`bryanpark/sudoku`](https://www.kaggle.com/datasets/bryanpark/sudoku/data) CSV (1M puzzles,
~47 blanks each). To use it, download `sudoku.csv` into `data/` and pass `--kaggle data/sudoku.csv`
to `train.py`/`evaluate.py`. Kaggle puzzles are then re-filled from their solutions down to the
current curriculum level.

**Curriculum.** Full 47-blank puzzles are far too hard to learn from scratch: a random agent never
finishes one, so reward is almost never positive. Training therefore starts at 3 blanks and moves
up 3 blanks every time the agent solves ≥ 80% of its last 200 episodes (capped at 45).

## 2. The three algorithms: what they are and why they were chosen

They cover the three main families of model-free DRL for discrete actions, and the third adds
domain knowledge to the second:

### DQN (Deep Q-Network): value-based, off-policy
* **Idea:** learn Q(s, a), the expected return of taking action *a* in state *s*, with a neural net.
  Act ε-greedily on it. Train on mini-batches from a **replay buffer** of past transitions against
  a slowly-updated **target network** (both stabilise learning). The update is
  Q(s,a) ← r + γ·maxₐ′ Q_target(s′,a′).
* **Why:** it is the classic baseline for discrete-action games (it beat Atari). Replay makes it
  sample-efficient, and it is the representative of value-based methods.
* **Expected weakness here:** it has to estimate 729 Q-values per state, most of them for illegal
  moves, and ε-greedy exploration in a 729-action space wastes many steps on illegal moves.

### PPO (Proximal Policy Optimization): policy-gradient, actor-critic, on-policy
* **Idea:** learn a stochastic policy π(a|s) directly (actor) plus a value function V(s) (critic)
  for advantage estimates (GAE). Each update maximises a **clipped surrogate objective**
  min(ρ·A, clip(ρ, 1±ε)·A), with ρ = π_new/π_old, so the policy never moves too far from the one
  that collected the data. Parallel environments plus several epochs per batch.
* **Why:** it is the most widely used, robust general-purpose DRL algorithm and SB3's default.
  It represents the policy-gradient family, and its entropy bonus and stochastic policy explore
  differently from DQN.

### MaskablePPO (PPO with invalid-action masking, `sb3-contrib`)
* **Idea:** identical to PPO, except the logits of actions that are illegal under the game rules are
  set to −∞ before the softmax. Their probability is exactly 0, so they are never sampled and
  receive no gradient.
* **Why:** in Sudoku most of the 729 actions are illegal at any moment, and that is known from the
  rules alone. Masking is the standard way to add this domain knowledge (it is used in AlphaStar,
  OpenAI Five, and many board-game agents). Comparing it with plain PPO isolates the effect of
  action masking, the key design question for this problem. It uses only the rules, not the solution.

(SB3 has no masked DQN, which is why masking is tested on the PPO side.
[SBX](https://stable-baselines3.readthedocs.io/en/master/guide/sbx.html), the JAX port of SB3, was
looked at for speed, but it has no MaskablePPO, so the project stays on PyTorch SB3.)
