# Augmented Random Search (ARS)

**A from-scratch numpy implementation of Augmented Random Search (V1 + V2, state normalization, top-b directions) for continuous control — with self-contained environments so training actually runs and reward improves toward the provable optimum.**

## Why this project

My 2020 RNTU minor project was **"Augmented Random Search for Continuous-Control Reinforcement Learning, built from scratch."** This repository is a clean, self-contained re-implementation of that work following Mania, Guy & Recht (2018). ARS is a striking result: a derivative-free method that perturbs a *linear* policy along random directions and matches far more complex deep-RL algorithms on standard control benchmarks. To make the learning genuinely verifiable without any RL framework, the repo ships its own numpy environments — including a Linear-Quadratic-Regulator whose optimal gain is computable via the Riccati recursion, so you can see ARS climb to within a few percent of provable optimality.

## Features

- **ARS from scratch** in numpy — no gym, no deep-learning framework.
- **Both variants**: **V1** (raw states) and **V2** (online state normalization via Welford running mean/variance).
- **Top-b directions** — rank the sampled directions by `max(r+, r-)` and update using only the best `b`.
- **Faithful update rule** — symmetric finite differences scaled by the standard deviation of the returns actually used.
- **Self-contained environments** (`envs.py`):
  - `LQREnv` — double-integrator Linear-Quadratic-Regulator with a **Riccati reference optimum** for benchmarking.
  - `PendulumEnv` — inverted-pendulum-like balancing (unstable about upright), solvable by linear feedback.
- **Learning curve** — an ASCII plot always prints; pass `--plot` for a matplotlib PNG (optional dependency).
- **Reproducible** (seeded) and **tested** (`test_ars.py`, 6 assertions incl. "reward must improve").

## Tech stack

- Core: Python 3 + **numpy**.
- Optional: **matplotlib** (only for `--plot`).

## Installation

```bash
pip install -r requirements.txt   # numpy (matplotlib optional)
```

## Usage

### Demo — short LQR run that reaches the optimum

```bash
python train.py --demo
```

Expected output (abridged):

```
============================================================
ARS V2  |  env: lqr  (obs=4, act=2, horizon=40)
N=16 directions, top_b=8, alpha=0.04, nu=0.05, iters=60
============================================================
  iter    5   avg reward =    -23.129
  iter   10   avg reward =    -16.238
  ...
  iter   60   avg reward =     -7.934

Learning curve (avg episode reward):
     -6.34 |                              *                      
     -9.24 |                          *        *   *   *   *    *
    -12.14 |             *    *   *                              
    ...
    -38.22 | *                                                   
           +----------------------------------------------------
             iter 0 .. 60

start reward :    -38.222
final reward :     -7.934
improvement  :     30.287
optimal (LQR):     -8.158   (Riccati reference)
progress start->optimal: 100.7%
```

ARS reaches the LQR optimum (the small overshoot past 100% is evaluation noise).

### Other runs

```bash
# Inverted-pendulum balancing (env-aware defaults are applied automatically)
python train.py --env pendulum --iters 200

# Compare V1 (no normalization) vs V2 on the LQR
python train.py --env lqr --version v1 --iters 100
python train.py --env lqr --version v2 --iters 100

# Save a PNG learning curve
python train.py --demo --plot        # writes out/learning_curve.png

# Full control of hyperparameters
python train.py --env lqr --directions 32 --top-b 16 \
    --step-size 0.05 --noise 0.05 --iters 100 --seed 1
```

Run the tests:

```bash
python test_ars.py
# 6/6 tests passed
```

## The ARS algorithm (as implemented)

1. Sample `N` random direction matrices `delta_i` (standard normal).
2. Roll out `M + nu*delta_i` and `M - nu*delta_i`, collecting returns `r+`, `r-` (V2 also updates the state normalizer during these rollouts).
3. Keep the top `b` directions ranked by `max(r+, r-)`.
4. Update `M += (alpha / (b * sigma_R)) * sum (r+_i - r-_i) * delta_i`, where `sigma_R` is the std of the returns used.

Because the policy is linear, everything is a few matrix operations — which is exactly why ARS is so surprising.

## Project structure

```
augmented-random-search/
├── ars.py           # Normalizer, LinearPolicy, ARSConfig, train() (from scratch)
├── envs.py          # LQREnv (+ Riccati optimum) and PendulumEnv (numpy, no gym)
├── train.py         # CLI: ASCII/PNG learning curve, V1/V2, --demo
├── test_ars.py      # 6 assert-based tests (no pytest needed)
├── requirements.txt # numpy (matplotlib optional)
├── out/             # generated learning-curve PNG (git-ignored)
├── README.md
├── LICENSE
└── .gitignore
```

## Notes

Augmented Random Search is a *random* search: results vary with the seed, and harder tasks (the pendulum) need more directions/iterations than the LQR. The LQR environment, with its Riccati-optimal reference, is the reliable showcase — ARS converges to optimal there across seeds.

Reference: Mania, Guy, Recht, "Simple random search provides a competitive approach to reinforcement learning" (2018).

## Disclaimer

Educational portfolio project re-implementing a published algorithm from scratch for learning and demonstration. The environments are simplified toy models, not high-fidelity physics simulators.

---

Built by **Arpit Gupta** — [LinkedIn](https://linkedin.com/in/arpit-gupta-060b302a7/) · [GitHub](https://github.com/arpitgupta369)
