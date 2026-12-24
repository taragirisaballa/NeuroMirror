import numpy as np
import pytest
from scipy.stats import norm

from neuromirror.real_or_fake import BANDS, CONTEXT_TYPES, UNIT_TYPES, detect, importance, window_features, windows


def column(X, labels, kind, unit):
    return X[:, labels.index((kind, unit))]


def test_windows_tile_each_run_and_never_cross_one():
    assert windows([slice(0, 120), slice(200, 230), slice(300, 350)], 50) == [
        slice(0, 50), slice(50, 100), slice(300, 350)]


def test_per_unit_features_on_known_spike_trains():
    counts = np.zeros((1, 50, 4))
    counts[0, :, 0] = 2
    counts[0, ::2, 1] = 2
    counts[0, 10, 2] = 3
    X, labels = window_features(counts, ["a", "b", "c", "d"], 0.02)
    assert len(labels) == 4 * len(UNIT_TYPES) + 3 + len(BANDS) and X.shape == (1, len(labels))
    assert column(X, labels, "spikes", "a")[0] == 100 and column(X, labels, "spikes", "b")[0] == 50
    assert column(X, labels, "Fano factor", "a")[0] == 0 and column(X, labels, "Fano factor", "b")[0] == 1
    assert np.isnan(column(X, labels, "Fano factor", "d")[0])
    assert column(X, labels, "most in a bin", "c")[0] == 3
    assert np.isnan(column(X, labels, "lag-1 autocorrelation", "a")[0])
    assert column(X, labels, "lag-1 autocorrelation", "b")[0] == pytest.approx(-49 / 50)


def test_population_features_find_synchrony_and_rhythm():
    rng = np.random.default_rng(0)
    t = np.arange(50) * 0.02
    rate = 0.5 * (1 + np.sin(2 * np.pi * 10 * t))
    rhythmic = rng.poisson(np.broadcast_to(rate[:, None], (50, 40)))[None]
    flat = rng.poisson(0.5, (1, 50, 40))
    X, labels = window_features(np.concatenate([rhythmic, flat]), list(range(40)), 0.02)
    power = {name: column(X, labels, f"power {name}", "population") for name in BANDS}
    assert power["8-13 Hz"][0] > 0.6 and power["8-13 Hz"][0] > 3 * power["8-13 Hz"][1]
    assert sum(p[1] for p in power.values()) == pytest.approx(1.0)
    pair = column(X, labels, "pairwise correlation", "population")
    assert pair[0] > 0.2 and abs(pair[1]) < 0.05
    assert column(X, labels, "population Fano factor", "population")[0] > 5


def test_context_features_compare_spikes_with_the_prediction():
    expected = np.broadcast_to((1 + np.sin(np.arange(50) / 4))[None, :, None], (1, 50, 2)).copy()
    counts = np.stack([expected[0, :, 0] * 3, np.full(50, 2.0)], axis=1)[None]
    X, labels = window_features(counts, ["a", "b"], 0.02, expected)
    assert len(labels) == 2 * (len(UNIT_TYPES) + len(CONTEXT_TYPES)) + 3 + len(BANDS) + 1
    assert column(X, labels, "follows prediction", "a")[0] == pytest.approx(1.0)
    assert np.isnan(column(X, labels, "follows prediction", "b")[0])
    total = expected[0, :, 0].sum()
    assert column(X, labels, "distance from prediction", "a")[0] == pytest.approx(2 * total / np.sqrt(total))


def test_the_classifier_scores_chance_on_identical_data_and_catches_a_difference():
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(5), 80)
    same = detect(rng.normal(size=(400, 6)), rng.normal(size=(400, 6)), groups)
    assert abs(same["auc"] - 0.5) < 0.06 and len(same["folds"]) == 5
    real = rng.normal(size=(400, 6))
    real[:, 0] += 1.5
    different = detect(real, rng.normal(size=(400, 6)), groups)
    best = norm.cdf(1.5 / np.sqrt(2))
    assert best - 0.1 < different["auc"] < best + 0.03
    assert importance(different, [0]) > 0.2 and abs(importance(different, [3, 4, 5])) < 0.03


def test_a_held_out_group_is_never_trained_on():
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(4), 50)
    marker = groups.astype(float)[:, None] + rng.normal(0, 0.01, (200, 1))
    result = detect(np.hstack([marker, np.ones((200, 1))]), np.hstack([marker, np.zeros((200, 1))]), groups)
    for f in result["folds"]:
        assert set(np.round(f["X"][:, 0]).astype(int)) == {f["group"]}
