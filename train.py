"""Train a from-scratch ARS policy on a self-contained numpy env.

Usage:
    python train.py --demo
    python train.py --env lqr --version v2 --iters 80
    python train.py --env pendulum --version v1 --iters 120 --plot
"""

from __future__ import annotations

import argparse

from ars import ARSConfig, train
from envs import LQREnv, PendulumEnv, make_env


# --------------------------------------------------------------------------- #
# ASCII learning curve (always available, no matplotlib needed)
# --------------------------------------------------------------------------- #
def ascii_curve(history, width=52, height=12):
    xs = [i for i, _ in history]
    ys = [r for _, r in history]
    lo, hi = min(ys), max(ys)
    span = (hi - lo) or 1.0
    grid = [[" "] * width for _ in range(height)]
    n = len(history)
    for idx, y in enumerate(ys):
        col = int(idx / max(n - 1, 1) * (width - 1))
        row = height - 1 - int((y - lo) / span * (height - 1))
        grid[row][col] = "*"
    lines = []
    for r, row in enumerate(grid):
        val = hi - (hi - lo) * r / (height - 1)
        lines.append("{:>10.2f} | {}".format(val, "".join(row)))
    lines.append(" " * 11 + "+" + "-" * width)
    lines.append(" " * 13 + "iter {} .. {}".format(xs[0], xs[-1]))
    return "\n".join(lines)


def maybe_plot(history, env_name, version, path="out/learning_curve.png"):
    try:
        import os

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("[plot] matplotlib not installed - skipping PNG "
              "(ASCII curve shown above).")
        return None
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    xs = [i for i, _ in history]
    ys = [r for _, r in history]
    plt.figure(figsize=(7, 4))
    plt.plot(xs, ys, marker="o")
    plt.title("ARS {} on {} - learning curve".format(version.upper(), env_name))
    plt.xlabel("iteration")
    plt.ylabel("average episode reward")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()
    print("[plot] saved", os.path.abspath(path))
    return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def run(env_name, cfg, plot=False):
    env = make_env(env_name)
    print("=" * 60)
    print("ARS {}  |  env: {}  (obs={}, act={}, horizon={})".format(
        cfg.version.upper(), env_name, env.observation_dim,
        env.action_dim, env.horizon))
    print("N={} directions, top_b={}, alpha={}, nu={}, iters={}".format(
        cfg.n_directions, cfg.top_b, cfg.step_size, cfg.noise, cfg.n_iters))
    print("=" * 60)

    def cb(it, ev):
        print("  iter {:>4}   avg reward = {:>10.3f}".format(it, ev))

    policy, normalizer, history = train(env, cfg, callback=cb)

    print("\nLearning curve (avg episode reward):")
    print(ascii_curve(history))

    start, final = history[0][1], history[-1][1]
    print("\nstart reward : {:>10.3f}".format(start))
    print("final reward : {:>10.3f}".format(final))
    print("improvement  : {:>10.3f}".format(final - start))

    if isinstance(env, LQREnv):
        opt = env.optimal_avg_reward()
        print("optimal (LQR): {:>10.3f}   (Riccati reference)".format(opt))
        progress = 100.0 * (final - start) / (opt - start + 1e-9)
        print("progress start->optimal: {:>5.1f}%".format(progress))

    if plot:
        maybe_plot(history, env_name, cfg.version)

    return history


def main(argv=None):
    ap = argparse.ArgumentParser(description="From-scratch ARS trainer.")
    ap.add_argument("--env", default="lqr", choices=["lqr", "pendulum"])
    ap.add_argument("--version", default="v2", choices=["v1", "v2"])
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--directions", type=int, default=16)
    ap.add_argument("--top-b", type=int, default=8)
    ap.add_argument("--step-size", type=float, default=None,
                    help="alpha (env-aware default if omitted).")
    ap.add_argument("--noise", type=float, default=None,
                    help="nu perturbation std (env-aware default if omitted).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", action="store_true",
                    help="Also save a PNG learning curve (needs matplotlib).")
    ap.add_argument("--demo", action="store_true",
                    help="Short LQR V2 run that visibly improves reward.")
    args = ap.parse_args(argv)

    if args.demo:
        cfg = ARSConfig(version="v2", n_directions=16, top_b=8,
                        step_size=0.04, noise=0.05, n_iters=60,
                        seed=1, eval_every=5)
        run("lqr", cfg, plot=args.plot)
        return

    # Env-aware defaults: the pendulum needs a larger step/noise than the LQR.
    defaults = {"lqr": (0.04, 0.05), "pendulum": (0.25, 0.20)}
    d_step, d_noise = defaults[args.env]
    step_size = d_step if args.step_size is None else args.step_size
    noise = d_noise if args.noise is None else args.noise

    cfg = ARSConfig(version=args.version, n_directions=args.directions,
                    top_b=args.top_b, step_size=step_size,
                    noise=noise, n_iters=args.iters, seed=args.seed,
                    eval_every=max(1, args.iters // 16))
    run(args.env, cfg, plot=args.plot)


if __name__ == "__main__":
    main()
