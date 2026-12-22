import numpy as np

from neuromirror.kinematics import WienerFilter
from neuromirror.refit import intended_velocity, refit


def test_intention_keeps_the_speed_and_points_at_the_target():
    cursor = np.array([[0.0, 0.0], [0.03, 0.04]])
    decoded = np.array([[0.0, -0.2], [0.1, 0.0]])
    target = np.array([[0.06, 0.08], [0.0, 0.0]])
    v = intended_velocity(cursor, decoded, target, half_width=0.0075)
    np.testing.assert_allclose(np.hypot(*v.T), [0.2, 0.1])
    np.testing.assert_allclose(v[0], [0.12, 0.16])
    np.testing.assert_allclose(v[1], [-0.06, -0.08])


def test_intention_is_still_while_on_the_target():
    cursor = np.array([[0.005, -0.005], [0.008, 0.0]])
    decoded = np.array([[0.3, 0.1], [0.3, 0.1]])
    target = np.zeros((2, 2))
    v = intended_velocity(cursor, decoded, target, half_width=0.0075)
    np.testing.assert_array_equal(v[0], [0.0, 0.0])
    assert np.hypot(*v[1]) > 0


def test_refit_learns_from_the_corrected_intention():
    rng = np.random.default_rng(0)
    n = 4000
    cursor = rng.uniform(-0.05, 0.05, (n, 2))
    target = rng.uniform(-0.05, 0.05, (n, 2))
    toward = target - cursor
    true = toward / np.hypot(*toward.T)[:, None] * 0.1
    counts = rng.poisson(np.exp(true @ rng.normal(0, 8, (2, 20)) - 1))
    angle = rng.normal(0, 1.0, n)
    decoded = np.column_stack([np.cos(angle) * true[:, 0] - np.sin(angle) * true[:, 1],
                               np.sin(angle) * true[:, 0] + np.cos(angle) * true[:, 1]])
    log = {"cursor": cursor, "decoded": decoded, "target": target, "counts": counts}
    np.testing.assert_allclose(intended_velocity(cursor, decoded, target, half_width=0.001), true, atol=1e-12)
    make = lambda: WienerFilter(history=1, alpha=1e-6)
    corrected = refit(make, log, half_width=0.001).predict(counts)
    raw = refit(make, log, half_width=0.001, correct=False).predict(counts)
    gain = lambda p: np.sum(p * true) / np.sum(true * true)
    assert abs(gain(raw) / gain(corrected) - np.exp(-0.5)) < 0.05
    err = lambda p: np.mean(np.sum((p - true) ** 2, axis=1))
    assert err(corrected) < err(raw)


def test_skipping_drops_the_bins_right_after_each_new_target():
    from neuromirror.refit import kept_runs
    target = np.array([[0, 0]] * 5 + [[1, 0]] * 6 + [[2, 0]] * 4, dtype=float)
    assert kept_runs(target, 3) == [slice(0, 5), slice(8, 11), slice(14, 15)]
    assert kept_runs(target, 0) == [slice(0, 15)]
