import numpy as np
import pytest

from neuromirror.kinematics import (Chain, KalmanFilter, RunningNormalizer, SilenceGuard, WienerFilter,
                                    lagged, r2)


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


def test_normalizer_tracks_a_gain_change_and_matches_its_live_steps():
    rng = np.random.default_rng(0)
    counts = np.vstack([rng.poisson(1.0, (2000, 3)), rng.poisson(4.0, (6000, 3))]).astype(float)
    normalizer = RunningNormalizer(np.ones(3), np.ones(3), halflife=300)
    out = normalizer.run(counts)
    assert abs(out[-2000:].mean()) < 0.15 and abs(out[-2000:].std() - 1.0) < 0.15
    live = normalizer.live()
    np.testing.assert_array_equal(np.array([live.step(r) for r in counts]), out)


def test_silence_guard_flags_a_dead_unit_after_the_expected_wait_only():
    guard = SilenceGuard([0.5, 0.5], threshold=1e-6).live()
    limit = int(np.ceil(np.log(1e6) / 0.5))
    alive = [guard.step(np.array([1.0 if t % 2 == 0 else 0.0, 0.0])) for t in range(limit + 5)]
    assert all(a[0] for a in alive)
    assert alive[limit - 2][1] and not alive[limit - 1][1]
    assert guard.step(np.array([0.0, 2.0]))[1]


@pytest.mark.parametrize("base", [WienerFilter(history=5), KalmanFilter()])
def test_guard_keeps_decoding_when_tuned_units_die(base):
    counts, velocity = tuned_population(units=40)
    base.fit([counts[:2000]], [velocity[:2000]])
    broken = counts.copy()
    broken[2000:, :20] = 0.0
    rates = counts[:2000].mean(axis=0)
    plain = r2(velocity[2300:], base.predict(broken)[2300:])
    guarded = Chain(base, guard=SilenceGuard(rates))
    rescued = r2(velocity[2300:], guarded.predict(broken)[2300:])
    assert rescued > plain + 0.1
    live = guarded.live()
    np.testing.assert_array_equal(np.array([live.step(r) for r in broken]), guarded.predict(broken))


def test_kalman_with_every_unit_silent_only_predicts():
    counts, velocity = tuned_population(units=5)
    model = KalmanFilter().fit([counts[:2000]], [velocity[:2000]])
    live = model.live()
    x = live.x.copy()
    out = live.step(counts[0], alive=np.zeros(5, dtype=bool))
    np.testing.assert_allclose(out, (model.A @ x)[:-1])


@pytest.mark.parametrize("base", [WienerFilter(history=5), KalmanFilter()])
def test_gap_aware_chain_coasts_through_missing_bins(base):
    counts, velocity = tuned_population()
    base.fit([counts[:2000]], [velocity[:2000]])
    complete = np.ones(len(counts), dtype=bool)
    complete[2100:3000:10] = False
    complete[2500:2520] = False
    holed = counts.copy()
    holed[~complete] = 0.0
    plain = r2(velocity[2000:], Chain(base).predict(holed, complete)[2000:])
    aware = Chain(base, gaps=True)
    coasted = aware.predict(holed, complete)
    assert r2(velocity[2000:], coasted[2000:]) > plain
    live = aware.live()
    np.testing.assert_array_equal(np.array([live.step(r) if ok else live.missing(r)
                                            for r, ok in zip(holed, complete)]), coasted)
