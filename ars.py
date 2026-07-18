"""Augmented Random Search (ARS), implemented from scratch with numpy.

Faithful to Mania, Guy & Recht (2018), "Simple random search provides a
competitive approach to reinforcement learning":

* linear policy  a = M s        (V1)         or  a = M (s - mean)/std   (V2)
* symmetric finite-difference perturbations  M +- nu * delta
* update scaled by the standard deviation of the returns actually used
* top-b directions:   rank directions by max(r+, r-), keep the best b
* V2 online state normalization (running mean / variance)

No external RL framework is required - only numpy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------- #
# Online state normalizer (V2)
# --------------------------------------------------------------------------- #
class Normalizer:
    """Running mean/variance via Welford's algorithm."""

    def __init__(self, dim):
        self.n = np.zeros(dim)
        self.mean = np.zeros(dim)
        self.mean_diff = np.zeros(dim)
        self.var = np.ones(dim)

    def observe(self, x):
        self.n += 1.0
        last_mean = self.mean.copy()
        self.mean += (x - self.mean) / self.n
        self.mean_diff += (x - last_mean) * (x - self.mean)
        self.var = np.where(self.n > 1, self.mean_diff / self.n, 1.0)
        self.var = np.maximum(self.var, 1e-8)

    def normalize(self, x):
        return (x - self.mean) / np.sqrt(self.var)


# --------------------------------------------------------------------------- #
# Linear policy
# --------------------------------------------------------------------------- #
class LinearPolicy:
    def __init__(self, obs_dim, act_dim):
        self.M = np.zeros((act_dim, obs_dim))

    def act(self, state, normalizer=None):
        s = normalizer.normalize(state) if normalizer is not None else state
        return self.M @ s


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class ARSConfig:
    version: str = "v2"          # "v1" (no norm) or "v2" (state normalization)
    n_directions: int = 16       # N: random directions per step
    top_b: int = 8               # b: best directions kept (<= N)
    step_size: float = 0.03      # alpha
    noise: float = 0.04          # nu: perturbation std
    n_iters: int = 80
    seed: int = 0
    eval_every: int = 5


# --------------------------------------------------------------------------- #
# Rollout
# --------------------------------------------------------------------------- #
def rollout(env, M, normalizer, rng, update_normalizer):
    """Run one episode with weight matrix M; return total reward."""
    state = env.reset(rng)
    total = 0.0
    done = False
    while not done:
        if update_normalizer and normalizer is not None:
            normalizer.observe(state)
        s = normalizer.normalize(state) if normalizer is not None else state
        action = M @ s
        state, reward, done = env.step(action)
        total += reward
    return total


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #
def train(env, cfg: ARSConfig, callback=None):
    """Train a linear policy with ARS. Returns (policy, normalizer, history).

    ``history`` is a list of (iteration, eval_reward).
    """
    assert cfg.top_b <= cfg.n_directions, "top_b must be <= n_directions"
    rng = np.random.default_rng(cfg.seed)
    obs_dim, act_dim = env.observation_dim, env.action_dim
    policy = LinearPolicy(obs_dim, act_dim)
    normalizer = Normalizer(obs_dim) if cfg.version == "v2" else None

    history = []

    def evaluate(episodes=10):
        # deterministic policy, no normalizer updates
        eval_rng = np.random.default_rng(cfg.seed + 9999)
        return float(np.mean([
            rollout(env, policy.M, normalizer, eval_rng, update_normalizer=False)
            for _ in range(episodes)]))

    history.append((0, evaluate()))

    for it in range(1, cfg.n_iters + 1):
        deltas = [rng.standard_normal(policy.M.shape)
                  for _ in range(cfg.n_directions)]
        rewards = []
        for delta in deltas:
            r_plus = rollout(env, policy.M + cfg.noise * delta, normalizer,
                             rng, update_normalizer=(cfg.version == "v2"))
            r_minus = rollout(env, policy.M - cfg.noise * delta, normalizer,
                              rng, update_normalizer=(cfg.version == "v2"))
            rewards.append((r_plus, r_minus))

        # rank by the stronger of the two symmetric rollouts, keep top b
        scores = [max(rp, rm) for rp, rm in rewards]
        order = np.argsort(scores)[::-1][:cfg.top_b]

        used = np.array([rewards[i] for i in order])          # (b, 2)
        sigma_r = used.std() + 1e-6
        step = np.zeros_like(policy.M)
        for i in order:
            rp, rm = rewards[i]
            step += (rp - rm) * deltas[i]
        policy.M += cfg.step_size / (cfg.top_b * sigma_r) * step

        if it % cfg.eval_every == 0 or it == cfg.n_iters:
            ev = evaluate()
            history.append((it, ev))
            if callback:
                callback(it, ev)

    return policy, normalizer, history
