import numpy as np
import pytest

from neuromirror.kinematics import KalmanFilter, WienerFilter, lagged, r2


def tuned_population(n_bins=3000, units=40, seed=0, bin_seconds=0.02):
    rng = np.random.default_rng(seed)
    velocity = np.zeros((n_bins, 2))
    for t in range(1, n_bins):
        velocity[t] = 0.97 * velocity[t - 1] + rng.normal(0, 1.5, 2)
    angles = rng.uniform(0, 2 * np.pi, units)
    preferred = np.column_stack([np.cos(angles), np.sin(angles)])
    rates = np.clip(20 + 2.0 * velocity @ preferred.T, 0, None)
    return rng.poisson(rates * bin_seconds).astype(float), velocity


def test_lagged_rows_hold_the_past_newest_first():
    counts = np.arange(8.0).reshape(4, 2)
    rows = lagged(counts, 2)
    assert rows[0].tolist() == [0, 1, 0, 0, 1]
    assert rows[3].tolist() == [6, 7, 4, 5, 1]


@pytest.mark.parametrize("model", [WienerFilter(history=5), KalmanFilter()])
def test_decoders_recover_velocity_from_tuned_neurons(model):
    counts, velocity = tuned_population()
    model.fit([counts[:2000]], [velocity[:2000]])
    assert r2(velocity[2000:], model.predict(counts[2000:])) > 0.5


@pytest.mark.parametrize("model", [WienerFilter(history=5), KalmanFilter()])
def test_live_steps_match_offline(model):
    counts, velocity = tuned_population()
    model.fit([counts[:2000]], [velocity[:2000]])
    live = model.live()
    stepped = np.array([live.step(row) for row in counts[2000:]])
    np.testing.assert_array_equal(stepped, model.predict(counts[2000:]))


def test_shuffled_spikes_decode_nothing():
    counts, velocity = tuned_population()
    shuffled = counts[np.random.default_rng(1).permutation(len(counts))]
    model = WienerFilter(history=5).fit([shuffled[:2000]], [velocity[:2000]])
    assert r2(velocity[2000:], model.predict(shuffled[2000:])) < 0.05


def test_r2_is_one_for_perfect_and_zero_for_the_mean():
    truth = np.random.default_rng(0).normal(size=(100, 2))
    assert r2(truth, truth) == 1.0
    assert r2(truth, np.tile(truth.mean(axis=0), (100, 1))) == pytest.approx(0.0)
