"""Export trained policy networks for the browser demo (demo/index.html).

    python demo/export_models.py

For every (version, algorithm) pair, uses results/<v>/<algo>/model.zip if training finished,
otherwise the newest checkpoint. Writes demo/models/<v>_<algo>.txt (float16 weights, base64: artifacts only serve text types) and
demo/models/manifest.json (layout, activation, skip coefficients, training steps).
Then re-checks that a numpy forward pass on the exported float16 weights picks the same action
as Stable-Baselines3 on random game states.
"""
import base64, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stable_baselines3 import DQN, PPO
from sudoku_rl.env import SudokuEnv
from sudoku_rl.policies import ALPHA_SCALE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "demo", "models")


def find_model(version, algo):
    d = os.path.join(ROOT, "results", version, algo)
    final = os.path.join(d, "model.zip")
    if os.path.exists(final):
        return final, None
    ck = os.path.join(d, "checkpoints")
    if not os.path.isdir(ck) or not os.listdir(ck):
        return None, None
    steps, f = max((int(f.split("_")[1]), f) for f in os.listdir(ck))
    return os.path.join(ck, f), steps


def load(version, algo, path):
    if algo == "maskable_ppo":
        from sb3_contrib import MaskablePPO
        custom = {}
        if version != "v1":
            from sudoku_rl.policies import legality_maskable_policy
            custom = {"policy_class": legality_maskable_policy()}
        return MaskablePPO.load(path, device="cpu", custom_objects=custom)
    return {"dqn": DQN, "ppo": PPO}[algo].load(path, device="cpu")


def layers(algo, model):
    sd = {k: v.detach().numpy().astype(np.float32) for k, v in model.policy.state_dict().items()}
    if algo == "dqn":
        p = "q_net.q_net."
        L = [(sd[p + "0.weight"], sd[p + "0.bias"]), (sd[p + "2.weight"], sd[p + "2.bias"]),
             (sd[p + "4.weight"], sd[p + "4.bias"])]
        beta, beta_f = sd.get("q_net.beta"), sd.get("q_net.beta_f")
        act = "relu"
    else:
        p = "mlp_extractor.policy_net."
        L = [(sd[p + "0.weight"], sd[p + "0.bias"]), (sd[p + "2.weight"], sd[p + "2.bias"]),
             (sd["action_net.weight"], sd["action_net.bias"])]
        beta, beta_f = sd.get("beta"), sd.get("beta_f")
        act = "tanh"
    alpha = float(ALPHA_SCALE * beta[0]) if beta is not None else 0.0
    gamma = float(ALPHA_SCALE * beta_f[0]) if beta_f is not None else 0.0
    return L, act, alpha, gamma


def np_forward(L, act, alpha, gamma, obs):
    f = np.tanh if act == "tanh" else (lambda x: np.maximum(x, 0))
    h = f(L[0][0] @ obs + L[0][1]); h = f(L[1][0] @ h + L[1][1]); out = L[2][0] @ h + L[2][1]
    if obs.shape[0] > 810: out = out + alpha * obs[810:810 + 729]
    if obs.shape[0] > 1539: out = out + gamma * obs[1539:]
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    manifest, rng = [], np.random.default_rng(0)
    for version in ("v1", "v2", "v3"):
        for algo in ("dqn", "ppo", "maskable_ppo"):
            path, ck_steps = find_model(version, algo)
            if not path:
                continue
            model = load(version, algo, path)
            L, act, alpha, gamma = layers(algo, model)
            # float16 storage; first layer transposed to [input][hidden] so the browser can sum
            # rows for the few non-zero (one-hot) inputs instead of a dense matmul
            arrays = [L[0][0].T, L[0][1], L[1][0], L[1][1], L[2][0], L[2][1]]
            half = [a.astype(np.float16) for a in arrays]
            name = f"{version}_{algo}"
            raw = b"".join(np.ascontiguousarray(a).tobytes() for a in half)
            with open(os.path.join(OUT, name + ".txt"), "w") as fh:
                fh.write(base64.b64encode(raw).decode("ascii"))
            # check: float16 numpy forward vs SB3 deterministic action on random mid-game states
            Lh = [(half[0].astype(np.float32).T, half[1].astype(np.float32)),
                  (half[2].astype(np.float32), half[3].astype(np.float32)),
                  (half[4].astype(np.float32), half[5].astype(np.float32))]
            env, agree, n = SudokuEnv(version=version), 0, 300
            env.explore_prob = 0.0
            for i in range(n):
                env.set_blanks(int(rng.integers(3, 46)))
                obs, _ = env.reset(seed=i)
                mask = env.action_masks()
                logits = np_forward(Lh, act, alpha, gamma, obs)
                if algo == "maskable_ppo":
                    logits = np.where(mask, logits, -np.inf)
                    sb3 = model.predict(obs, deterministic=True, action_masks=mask)[0]
                else:
                    sb3 = model.predict(obs, deterministic=True)[0]
                agree += int(np.argmax(logits) == sb3)
            steps = int(ck_steps if ck_steps is not None else model.num_timesteps)
            manifest.append(dict(id=name, version=version, algo=algo, file=f"models/{name}.txt",
                                 inputs=int(L[0][0].shape[1]), hidden=512, activation=act,
                                 alpha=round(alpha, 4), gamma=round(gamma, 4), steps=steps,
                                 finished=ck_steps is None, agreement=agree / n))
            print(f"{name:18s} steps={steps:>8d} alpha={alpha:7.2f} gamma={gamma:7.2f} "
                  f"same action as SB3: {agree}/{n}  size={os.path.getsize(os.path.join(OUT, name + '.txt')) / 1e6:.1f} MB")
    with open(os.path.join(OUT, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)


if __name__ == "__main__":
    main()
