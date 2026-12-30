"""Run the whole project with one command, in one terminal:

    python run_all.py               # train every unfinished run, then evaluate and update the demo
    python run_all.py --eval-only   # skip training: evaluate and update the demo with what exists

Training runs go in parallel as background child processes, with no extra windows. Each one
resumes from its newest checkpoint, so you can stop with Ctrl+C and start again later. Output
goes to results/<version>/train_<algo>.log, and this window shows one progress table.
"""
import argparse, csv, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
VERSIONS = ("v1", "v2", "v3")
ALGOS = ("dqn", "ppo", "maskable_ppo")
NAMES = {"dqn": "DQN", "ppo": "PPO", "maskable_ppo": "MaskablePPO"}


def finished(v, a):
    return os.path.exists(os.path.join(ROOT, "results", v, a, "model.zip"))


def progress(v, a):
    """(timesteps, level, success) from the run's curriculum log, or zeros."""
    p = os.path.join(ROOT, "results", v, a, "curriculum.csv")
    try:
        with open(p, newline="") as f:
            rows = list(csv.reader(f))
        last = rows[-1]
        return int(last[0]), int(last[1]), float(last[2])
    except (OSError, IndexError, ValueError):
        return 0, 0, 0.0


def fmt_time(sec):
    if sec is None: return "--"
    h, m = divmod(int(sec) // 60, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m"


def train(runs, steps, threads):
    env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3", "PYTHONUTF8": "1"}
    procs = {}
    for v, a in runs:
        log = open(os.path.join(ROOT, "results", v, f"train_{a}.log"), "a", encoding="utf-8")
        cmd = [sys.executable, "train.py", "--algo", a, "--version", v, "--steps", str(steps),
               "--threads", str(threads), "--resume"]
        procs[(v, a)] = (subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env), log)
    start = {k: (time.time(), progress(*k)[0]) for k in procs}
    print(f"Training {len(procs)} run(s) in the background. Ctrl+C stops them (they resume next time).\n")
    try:
        while True:
            lines = []
            for (v, a), (p, _) in procs.items():
                t, level, sr = progress(v, a)
                t0, s0 = start[(v, a)]
                rate = (t - s0) / max(1e-9, time.time() - t0)
                eta = (steps - t) / rate if rate > 0 and t < steps else None
                state = "done" if p.poll() == 0 else (f"FAILED (exit {p.poll()}, see log)" if p.poll() is not None else f"ETA {fmt_time(eta)}")
                lines.append(f"  {NAMES[a] + ' (' + v + ')':20s} {t / 1e6:5.2f}M / {steps / 1e6:.1f}M steps   "
                             f"level {level:2d} blanks   success {100 * sr:5.1f}%   {state}")
            print(time.strftime("%H:%M") + "\n" + "\n".join(lines) + "\n", flush=True)
            if all(p.poll() is not None for p, _ in procs.values()):
                break
            time.sleep(60)
    except KeyboardInterrupt:
        print("\nStopping training (progress is kept in the checkpoints)...")
        for p, _ in procs.values():
            p.terminate()
        for p, _ in procs.values():
            p.wait()
        return False
    finally:
        for _, log in procs.values():
            log.close()
    return all(p.returncode == 0 for p, _ in procs.values())


def run_step(title, cmd):
    print(f"== {title}", flush=True)
    env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3", "PYTHONUTF8": "1"}
    return subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env).returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=1_500_000, help="training steps per run")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads per run")
    ap.add_argument("--eval-only", action="store_true", help="skip training")
    ap.add_argument("--episodes", type=int, default=200, help="evaluation puzzles per level")
    a = ap.parse_args()

    if not a.eval_only:
        runs = [(v, al) for v in VERSIONS for al in ALGOS if not finished(v, al)]
        if runs and not train(runs, a.steps, a.threads):
            print("Training did not finish. Run `python run_all.py` again to continue.")
            return
        if not runs:
            print("All training runs are already finished.")
    ok = run_step("Evaluating all agents and baselines (results/eval.csv + plots)",
                  ["evaluate.py", "--episodes", str(a.episodes)])
    ok &= run_step("Exporting models for the demo (demo/models)", ["demo/export_models.py"])
    print("\nDone." if ok else "\nA step failed; see the messages above.")
    print("Demo: python -m http.server 8765 --directory demo   then open http://localhost:8765")


if __name__ == "__main__":
    main()
