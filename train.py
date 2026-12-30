"""Train one DRL algorithm on Sudoku with an automatic curriculum on the number of blanks.

    python train.py --algo dqn          --steps 500000   [--version v1|v2]
    python train.py --algo ppo          --steps 500000
    python train.py --algo maskable_ppo --steps 500000
    (optional) --kaggle data/sudoku.csv  -> train on real Kaggle puzzles instead of generated ones
"""
import argparse, collections, csv, os, time
import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from sudoku_rl.env import SudokuEnv
from sudoku_rl.puzzles import load_kaggle_csv, with_blanks

START, STEP, MAX_LEVEL = 3, 3, 45   # curriculum: start at 3 blanks, +3 when mastered


class KagglePuzzleEnv(SudokuEnv):
    """Samples a real Kaggle puzzle each episode and keeps `blanks` of its empty cells."""
    def __init__(self, pool, **kw):
        super().__init__(**kw); self.pool = pool
    def reset(self, seed=None, options=None):
        if options is None or "puzzle" not in options:
            if seed is not None: super().reset(seed=seed)
            q, s = self.pool[self.np_random.integers(len(self.pool))]
            b = self.blanks
            n = int(self.np_random.integers(b[0], b[1] + 1)) if isinstance(b, (tuple, list)) else int(b)
            options = {"puzzle": with_blanks(q, s, n, self.np_random)}
        return super().reset(seed=None, options=options)


class Curriculum(BaseCallback):
    """Raise difficulty when recent success rate >= threshold; log progress to CSV."""
    def __init__(self, log_path, window=200, threshold=0.8, resume_level=None):
        super().__init__()
        self.level = resume_level or START
        self.window, self.threshold = window, threshold
        self.recent = collections.deque(maxlen=window)
        self.f = open(log_path, "a" if resume_level else "w", newline=""); self.w = csv.writer(self.f)
        if not resume_level:
            self.w.writerow(["timesteps", "level", "success", "illegal_per_ep", "fill_ratio"])
        self.ill, self.fill = collections.deque(maxlen=window), collections.deque(maxlen=window)

    def _set(self):
        self.training_env.env_method("set_blanks", (max(1, self.level - STEP + 1), self.level))

    def _on_training_start(self):
        self._set()

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done and info["blanks"] <= self.level:   # skip exploration episodes on harder boards
                self.recent.append(float(info["is_success"]))
                self.ill.append(info["illegal"]); self.fill.append(info["filled"] / max(1, info["blanks"]))
        if self.n_calls % 500 == 0 and self.recent:
            sr = np.mean(self.recent)
            self.w.writerow([self.num_timesteps, self.level, sr, np.mean(self.ill), np.mean(self.fill)]); self.f.flush()
            self.logger.record("curriculum/level", self.level)
            self.logger.record("curriculum/success", sr)
            if len(self.recent) == self.window and sr >= self.threshold and self.level < MAX_LEVEL:
                self.level = min(MAX_LEVEL, self.level + STEP); self.recent.clear(); self._set()
                print(f"[{self.num_timesteps}] curriculum -> {self.level} blanks")
        return True

    def _on_training_end(self):
        self.f.close()


def latest_checkpoint(out):
    """(path, steps) of the newest checkpoint in out/checkpoints, or (None, 0)."""
    d = os.path.join(out, "checkpoints")
    found = [(int(f.split("_")[1]), os.path.join(d, f)) for f in os.listdir(d)] if os.path.isdir(d) else []
    if not found:
        return None, 0
    steps, path = max(found)
    return path, steps


def rewind_curriculum_log(path, steps):
    """Drop log rows written after the checkpoint and return the curriculum level at that point."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    kept = [rows[0]] + [r for r in rows[1:] if int(r[0]) <= steps]
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(kept)
    return int(kept[-1][1]) if len(kept) > 1 else START


def load_model(algo, version, path, env):
    custom = {}
    if algo == "maskable_ppo":
        from sb3_contrib import MaskablePPO as cls
        if version != "v1":
            from sudoku_rl.policies import legality_maskable_policy
            custom = {"policy_class": legality_maskable_policy()}
    else:
        cls = {"dqn": DQN, "ppo": PPO}[algo]
    return cls.load(path, env=env, device="cpu", custom_objects=custom)


def build(algo, env, seed, version):
    """v1: plain MLP policies. v2: same MLPs plus the learned legality skip connection
    (sudoku_rl/policies.py)."""
    from sudoku_rl.policies import LegalityDQNPolicy, LegalityPPOPolicy, legality_maskable_policy
    v2 = version != "v1"  # v2 and v3 both use the skip-connection policies
    pk = dict(net_arch=[512, 512])
    if algo == "dqn":
        return DQN(LegalityDQNPolicy if v2 else "MlpPolicy", env, learning_rate=1e-4, buffer_size=200_000, learning_starts=10_000,
                   batch_size=256, gamma=0.99, train_freq=4, gradient_steps=1,
                   target_update_interval=5_000, exploration_fraction=0.2,
                   exploration_final_eps=0.05, policy_kwargs=pk, seed=seed, verbose=0)
    kw = dict(learning_rate=3e-4, n_steps=256, batch_size=512, n_epochs=4, gamma=0.99,
              gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
              policy_kwargs=dict(net_arch=dict(pi=[512, 512], vf=[512, 512])), seed=seed, verbose=0)
    if algo == "ppo":
        return PPO(LegalityPPOPolicy if v2 else "MlpPolicy", env, **kw)
    from sb3_contrib import MaskablePPO
    return MaskablePPO(legality_maskable_policy() if v2 else "MlpPolicy", env, **kw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", required=True, choices=["dqn", "ppo", "maskable_ppo"])
    p.add_argument("--steps", type=int, default=500_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kaggle", default=None, help="path to Kaggle sudoku.csv (optional)")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--resume", action="store_true", help="continue from the newest checkpoint")
    p.add_argument("--version", default="v2", choices=["v1", "v2", "v3"], help="env version (see sudoku_rl/env.py)")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    out = os.path.join("results", a.version, a.algo); os.makedirs(out, exist_ok=True)

    if a.kaggle:
        pool = load_kaggle_csv(a.kaggle, n=200_000)
        env_cls, env_kw = KagglePuzzleEnv, dict(pool=pool, blanks=START, version=a.version)
    else:
        env_cls, env_kw = SudokuEnv, dict(blanks=START, version=a.version)
    n_envs = 4 if a.algo == "dqn" else 8
    env = make_vec_env(env_cls, n_envs=n_envs, seed=a.seed, env_kwargs=env_kw,
                       wrapper_class=Monitor, wrapper_kwargs=dict(info_keywords=("is_success",)))
    log = os.path.join(out, "curriculum.csv")
    ckpt_path, done_steps = latest_checkpoint(out) if a.resume else (None, 0)
    if ckpt_path:
        # Note: DQN's replay buffer is not checkpointed (several GB), so it refills after a resume.
        model = load_model(a.algo, a.version, ckpt_path, env)
        cb = Curriculum(log, resume_level=rewind_curriculum_log(log, done_steps))
        print(f"resuming from {ckpt_path} at level {cb.level}", flush=True)
    else:
        model = build(a.algo, env, a.seed, a.version)
        cb = Curriculum(log)
    t = time.time()
    # checkpoints every ~100k steps so an interrupted run still leaves a usable model
    ckpt = CheckpointCallback(save_freq=max(1, 100_000 // n_envs), save_path=os.path.join(out, "checkpoints"), name_prefix="model")
    model.learn(total_timesteps=a.steps - done_steps, callback=CallbackList([cb, ckpt]),
                reset_num_timesteps=not ckpt_path, progress_bar=False)
    model.save(os.path.join(out, "model"))
    print(f"{a.algo}: done in {(time.time() - t) / 60:.1f} min, final level {cb.level} blanks")


if __name__ == "__main__":
    main()
