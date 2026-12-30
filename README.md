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

## 3. Results

Every agent was trained for 1.5M steps with the same curriculum, then evaluated deterministically on
200 unseen generated puzzles per difficulty (same seeded puzzles for every agent; `evaluate.py`).
The baselines are a uniformly random agent, a random agent restricted to legal moves, and a
hand-written heuristic that plays a forced move when there is one and otherwise a random legal move.

**Solved puzzles (%) by number of blank cells**

| Agent | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 |
|---|---|---|---|---|---|---|---|---|---|
| Random | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Random (legal moves) | 99.5 | 83.5 | 63.5 | 39.5 | 6 | 2 | 0.5 | 0 | 0 |
| Heuristic: forced moves first | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 98.5 | 97 |
| DQN (v1) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| PPO (v1) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| MaskablePPO (v1) | 99 | 90 | 66.5 | 35.5 | 14.5 | 1.5 | 0.5 | 0 | 0 |
| DQN (v2) | 99.5 | 91.5 | 75.5 | 48 | 19 | 8 | 1 | 0.5 | 0 |
| PPO (v2) | 99.5 | 87.5 | 62 | 36.5 | 13.5 | 0 | 0 | 0 | 0 |
| MaskablePPO (v2) | 100 | 91.5 | 70 | 41.5 | 16.5 | 2.5 | 1 | 0 | 0 |
| **DQN (v3)** | 100 | 100 | 100 | 100 | 100 | 99 | 91 | 72 | 31 |
| **PPO (v3)** | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 97.5 | **94.5** |
| **MaskablePPO (v3)** | 100 | 100 | 100 | 100 | 100 | 99.5 | 99.5 | 98 | **93** |

![Success vs blanks](results/success_vs_blanks.png)
![Learning curves](results/learning_curves.png)

**Learned skip coefficients** (α = weight on the legality bits, γ = weight on the forced-move bits):

| | DQN | PPO | MaskablePPO |
|---|---|---|---|
| v2 | α 2.4 | α 22.2 | α 0.06 |
| v3 | α 2.5, γ 1.0 | α 13.2, γ 17.7 | α −0.02, γ 18.4 |

### Real puzzles: Kaggle `bryanpark/sudoku`

All agents were trained only on generated puzzles. To test generalisation to a real dataset,
`evaluate_kaggle.py` plays the **last 1,000 puzzles** of the Kaggle dataset (1M puzzles) exactly as
published: 45–50 blanks, mean 47.2. That is harder than anything in the training curriculum, which
was capped at 45.

| Agent | Solved | Cells filled | Illegal moves / episode |
|---|---|---|---|
| Random | 0% | 7.0% | 21.9 |
| Random (legal moves) | 0% | 7.0% | 0 |
| Heuristic: forced moves first | 100% | 100% | 0 |
| DQN / PPO (v1) | 0% | 0.3–0.4% | 135 |
| MaskablePPO (v1) | 0% | 7.2% | 0 |
| DQN / PPO / MaskablePPO (v2) | 0% | 7.1–10.7% | 0 |
| DQN (v3) | 49.2% | 62.3% | 0 |
| **PPO (v3)** | **100%** | 100% | 0 |
| **MaskablePPO (v3)** | **99.9%** | 100% | 0 |

![Kaggle results](results/kaggle_success.png)

The v3 PPO agents solve the real puzzles, and they score *higher* than on generated 45-blank
puzzles (100% vs 94.5%). The Kaggle puzzles have a unique solution, and all 1,000 of them can be
solved with singles alone, which is why the heuristic also gets 100%. Our generated puzzles blank cells at
random, so some of them need a guess. The ranking is the same as on generated puzzles: PPO ≈
MaskablePPO ≫ DQN ≫ v1/v2 agents ≈ random.

### Discussion

**v1: only masking works.** With just the board as input, DQN and PPO never learned the rules.
They made about 73 illegal moves per episode in evaluation and solved nothing, not even 5-blank
puzzles. 
The illegal-move penalty is small and nothing ends the episode, so the agent can keep repeating a
bad move. Inferring "digit already in this row/column/box" from a one-hot board is a hard
relational pattern for an MLP. MaskablePPO never faces this problem, because illegal moves cannot be
sampled. It learned immediately, but only to the level of the random-legal baseline.

**v2: everyone learns the rules, nobody learns Sudoku.** Exposing the legality bits and ending the
episode on an illegal move fixed DQN and PPO: 0 illegal moves, and the learned α shows how. PPO put
α = 22 on the legality bits, which is effectively a self-learned action mask. MaskablePPO left
α ≈ 0 because the mask already did that job.
But all v2 agents performed about as well as *random legal moves*, with DQN a few points better.
Once legal, every move earns the same +0.1. The only learning signal that separates good moves from
bad is the final ±1, and a legal-but-wrong guess is only punished many steps later, when it causes
a dead end. That credit-assignment problem is too hard to solve within 1.5M steps.

**v3: shaping on forced moves.** Forced moves are always correct, so rewarding them (+0.2) and
not guesses (0) gives immediate feedback about move *quality*, not just legality. All three
algorithms jumped from ≈0% to near-perfect at 30–35 blanks. The learned γ ≈ 18 for both PPO
variants shows they rely on the forced-move features. They also learned to play the forced move
*first*, which is the whole strategy of the heuristic, and they reach the heuristic's level
(93–94.5% vs 97% at 45 blanks).

**Why the algorithms differ:**
* **DQN** is the weakest on hard puzzles (31% at 45 blanks). Its ε-greedy exploration (5% random
  actions even late in training) almost always picks an illegal action among the 729, which in
  v2/v3 ends the episode. Its training success was therefore ~50% at 12 blanks, and the curriculum
  never got past level 12, so DQN rarely trained on hard boards except in exploration episodes. Its
  greedy evaluation policy is much better than its training numbers. It also learned only small skip
  weights (α 2.5, γ 1.0), because Q-values are regression targets whose scale is set by the
  rewards, not logits that can be pushed arbitrarily high.
* **PPO** learned both the rules (α 13) and the strategy (γ 18) through its own policy. Its
  stochastic policy explores *within* the high-probability legal moves, so the curriculum reached 45
  blanks.
* **MaskablePPO** reached the same final level as PPO (93% vs 94.5% at 45 blanks; the difference is
  within noise for 200 puzzles). Masking helped most where nothing else did: in v1 it was the only
  agent that learned anything, and it learns faster early on (learning curves). Once the
  environment exposes legality (v2/v3), plain PPO can learn its own mask, and the gap closes.

**Conclusion.** The choice of algorithm mattered less than *how the problem is presented*:
1. Rule knowledge, either through action masking or legality features plus a hard penalty.
2. A reward that values *good* moves, not just legal ones.

With both, the policy-gradient agents learned the "forced moves first" strategy. They solve 93–95% of
generated 45-blank puzzles and 99.9–100% of real Kaggle puzzles. Neither the RL agents nor the heuristic search or backtrack. The remaining failures
are puzzles that need a guess, where a solver would branch and these agents cannot.

## 4. Live demo

Online (private link, share it from the page's Share menu): https://claude.ai/artifact/YDyoMr39JkaNz8SVDSqR3Q

`demo/index.html` plays the trained agents in the browser. Pick DQN, PPO or MaskablePPO and an env
version, set the number of blanks, then step through a game or let it play. The page also shows the
agent's top 5 move probabilities (Q-values for DQN), and a benchmark runs every agent and baseline
on the same seeded puzzles.

`python demo/export_models.py` exports each network's weights as float16. It uses the finished
model, or the newest checkpoint if training isn't done, and checks that the exported network
picks the same move as SB3. To try it locally: `python -m http.server 8765 --directory demo`,
then open http://localhost:8765.

## 5. How to run

One command runs everything:

```powershell
pip install gymnasium stable-baselines3 sb3-contrib torch pandas matplotlib
python run_all.py
```

`run_all.py` trains every unfinished (version, algorithm) run in parallel in the background and
prints one progress table every minute. Then it evaluates every agent and baseline
(`results/eval.csv` and plots) and re-exports the models for the demo. Ctrl+C stops training. Each
run saves a checkpoint every 100k steps, so running `python run_all.py` again picks up where it left
off. `python run_all.py --eval-only` skips training.

Individual steps, if needed:

```powershell
python tests_sanity.py                                              # env checks + random baselines
python train.py --algo maskable_ppo --version v3 --steps 1500000    # one run (add --resume to continue)
python evaluate.py --episodes 200                                   # -> results/eval.csv + plots
python evaluate_kaggle.py --n 1000                                  # needs data/sudoku.csv from Kaggle
python demo/export_models.py                                        # -> demo/models for the web demo
```
