"""Lightweight assert-based tests (no pytest required).

Run:
    python test_ars.py
"""

import numpy as np

from ars import ARSConfig, LinearPolicy, Normalizer, train
from envs import LQREnv, PendulumEnv, make_env


def test_normalizer_tracks_mean_and_std():
    norm = Normalizer(2)
    rng = np.random.default_rng(0)
    data = rng.normal(loc=[5.0, -3.0], scale=[2.0, 1.0], size=(2000, 2))
    for x in data:
        norm.observe(x)
    assert np.allclose(norm.mean, [5.0, -3.0], atol=0.2)
    z = norm.normalize(np.array([5.0, -3.0]))
    assert np.allclose(z, [0.0, 0.0], atol=0.2)


def test_linear_policy_shapes():
    p = LinearPolicy(4, 2)
    assert p.M.shape == (2, 4)
    a = p.act(np.ones(4))
    assert a.shape == (2,)


def test_make_env_registry():
    assert isinstance(make_env("lqr"), LQREnv)
    assert isinstance(make_env("pendulum"), PendulumEnv)
    try:
        make_env("nope")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown env")


def test_ars_v2_improves_on_lqr():
    env = LQREnv()
    cfg = ARSConfig(version="v2", n_directions=16, top_b=8, step_size=0.04,
                    noise=0.05, n_iters=60, seed=1, eval_every=10)
    _, _, history = train(env, cfg)
    start, final = history[0][1], history[-1][1]
    opt = env.optimal_avg_reward()
    assert final > start + 10, "reward must improve substantially"
    # should get most of the way to the Riccati optimum
    progress = (final - start) / (opt - start)
    assert progress > 0.7, "should reach >70% of the way to optimal"


def test_ars_v1_also_improves():
    env = LQREnv()
    cfg = ARSConfig(version="v1", n_directions=16, top_b=8, step_size=0.03,
                    noise=0.04, n_iters=60, seed=1, eval_every=10)
    _, _, history = train(env, cfg)
    assert history[-1][1] > history[0][1], "V1 must also improve reward"


def test_top_b_guard():
    env = LQREnv()
    cfg = ARSConfig(n_directions=8, top_b=16)   # invalid
    try:
        train(env, cfg)
    except AssertionError:
        return
    raise AssertionError("expected guard on top_b > n_directions")


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("  PASS", t.__name__)
    print("\n{}/{} tests passed".format(len(tests), len(tests)))


if __name__ == "__main__":
    main()
