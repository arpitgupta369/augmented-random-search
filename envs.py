"""Self-contained numpy control environments (no gym dependency).

Two classic continuous-control toy problems that a *linear* policy can solve,
so from-scratch ARS visibly improves reward within a short run:

* ``LQREnv``      - a double-integrator Linear-Quadratic-Regulator. The optimal
                    gain is computable via the discrete Riccati recursion, so we
                    can report how close ARS gets to optimal.
* ``PendulumEnv`` - an inverted-pendulum-like balancing task (unstable about the
                    upright equilibrium), solvable by a linear feedback policy.

Each env exposes: ``observation_dim``, ``action_dim``, ``horizon``,
``reset(rng) -> state`` and ``step(action) -> (state, reward, done)``.
"""

from __future__ import annotations

import numpy as np


class LQREnv:
    """Two decoupled double integrators; cost x'Qx + u'Ru, reward = -cost."""

    def __init__(self, dof=2, dt=0.1, horizon=40, x_clip=10.0, u_clip=5.0):
        self.dof = dof
        n = 2 * dof
        self.observation_dim = n
        self.action_dim = dof
        self.horizon = horizon
        self.dt = dt
        self.x_clip = x_clip
        self.u_clip = u_clip

        A = np.eye(n)
        B = np.zeros((n, dof))
        for i in range(dof):
            p, v = 2 * i, 2 * i + 1
            A[p, v] = dt          # position integrates velocity
            B[v, i] = dt          # actuation on velocity
        self.A, self.B = A, B
        self.Q = np.eye(n)
        self.R = 0.05 * np.eye(dof)
        self._x = np.zeros(n)
        self._t = 0

    def reset(self, rng):
        n = self.observation_dim
        x = np.zeros(n)
        for i in range(self.dof):
            x[2 * i] = rng.uniform(-1.0, 1.0)      # position
            x[2 * i + 1] = rng.uniform(-0.5, 0.5)  # velocity
        self._x = x
        self._t = 0
        return self._x.copy()

    def step(self, u):
        u = np.clip(np.asarray(u, dtype=float), -self.u_clip, self.u_clip)
        x = self._x
        cost = float(x @ self.Q @ x + u @ self.R @ u)
        x = self.A @ x + self.B @ u
        x = np.clip(x, -self.x_clip, self.x_clip)
        self._x = x
        self._t += 1
        done = self._t >= self.horizon
        return x.copy(), -cost, done

    # --- reference optimal (for reporting only) ------------------------- #
    def optimal_gain(self, iters=500):
        A, B, Q, R = self.A, self.B, self.Q, self.R
        P = Q.copy()
        for _ in range(iters):
            BtP = B.T @ P
            K = np.linalg.solve(R + BtP @ B, BtP @ A)
            P = Q + A.T @ P @ A - A.T @ P @ B @ K
        return K  # optimal control is u = -K x

    def optimal_avg_reward(self, episodes=20, seed=0):
        K = self.optimal_gain()
        rng = np.random.default_rng(seed)
        totals = []
        for _ in range(episodes):
            s = self.reset(rng)
            total = 0.0
            done = False
            while not done:
                s, r, done = self.step(-K @ s)
                total += r
            totals.append(total)
        return float(np.mean(totals))


class PendulumEnv:
    """Inverted-pendulum-like balancing (unstable at upright theta=0)."""

    def __init__(self, dt=0.05, horizon=40, g=9.8, length=1.0,
                 theta_clip=np.pi, dtheta_clip=8.0, u_clip=15.0):
        self.observation_dim = 2      # [theta, theta_dot]
        self.action_dim = 1
        self.horizon = horizon
        self.dt = dt
        self.g = g
        self.length = length
        self.theta_clip = theta_clip
        self.dtheta_clip = dtheta_clip
        self.u_clip = u_clip
        self._s = np.zeros(2)
        self._t = 0

    def reset(self, rng):
        self._s = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)])
        self._t = 0
        return self._s.copy()

    def step(self, u):
        u = float(np.clip(np.asarray(u).ravel()[0], -self.u_clip, self.u_clip))
        theta, dtheta = self._s
        # gravity destabilises the upright equilibrium: theta_ddot ~ +sin(theta)
        ddtheta = (self.g / self.length) * np.sin(theta) - 0.1 * dtheta + u
        dtheta = np.clip(dtheta + self.dt * ddtheta, -self.dtheta_clip,
                         self.dtheta_clip)
        theta = np.clip(theta + self.dt * dtheta, -self.theta_clip,
                        self.theta_clip)
        self._s = np.array([theta, dtheta])
        self._t += 1
        reward = -(theta ** 2 + 0.1 * dtheta ** 2 + 0.001 * u ** 2)
        done = self._t >= self.horizon
        return self._s.copy(), reward, done


ENVS = {"lqr": LQREnv, "pendulum": PendulumEnv}


def make_env(name, **kwargs):
    if name not in ENVS:
        raise ValueError("unknown env '{}'; choose from {}".format(
            name, list(ENVS)))
    return ENVS[name](**kwargs)
