from fractions import Fraction

import numpy as np
import pytest

from neuromirror.session import Spikes
from neuromirror.spike_scenarios import (FalseSpikes, MergedUnits, MissedSpikes, RateDrift,
                                         TimingJitter, UnitDropout)


def poisson_spikes(units=6, rate=20.0, seconds=100.0, seed=0):
    rng = np.random.default_rng(seed)
    ticks = [np.sort(rng.integers(0, int(seconds * 1000), rng.poisson(rate * seconds))) for _ in range(units)]
    return Spikes([f"u{i}" for i in range(units)], ticks, Fraction(1, 1000))


ALL = [lambda: UnitDropout([1, 3], 40.0), lambda: MissedSpikes(0.3, seed=2), lambda: FalseSpikes(5.0, 100.0, seed=2),
       lambda: MergedUnits([(0, 4)]), lambda: RateDrift(0.5, 100.0, seed=2), lambda: TimingJitter(0.005, seed=2)]


@pytest.mark.parametrize("make", ALL)
def test_scenarios_are_seeded_sorted_and_leave_the_input_alone(make):
    spikes = poisson_spikes()
    before = [t.copy() for t in spikes.ticks]
    a, b = make().apply(spikes), make().apply(spikes)
    for x, y, original, now in zip(a.ticks, b.ticks, before, spikes.ticks):
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(original, now)
        assert np.all(np.diff(x) >= 0) and (len(x) == 0 or x[0] >= 0)
    assert a.units == spikes.units and a.resolution == spikes.resolution


def test_dropout_silences_only_the_chosen_units_after_onset():
    spikes = poisson_spikes()
    out = UnitDropout([1, 3], 40.0).apply(spikes)
    for i, (old, new) in enumerate(zip(spikes.ticks, out.ticks)):
        np.testing.assert_array_equal(new, old[old < 40000] if i in (1, 3) else old)


def test_missed_spikes_remove_about_the_fraction_and_keep_only_real_spikes():
    spikes = poisson_spikes()
    out = MissedSpikes(0.3, seed=1).apply(spikes)
    assert abs(out.count / spikes.count - 0.7) < 0.03
    for old, new in zip(spikes.ticks, out.ticks):
        assert np.isin(new, old).all()


def test_false_spikes_add_poisson_counts_at_the_rate():
    spikes = poisson_spikes()
    out = FalseSpikes(5.0, 100.0, seed=1).apply(spikes)
    added = out.count - spikes.count
    expected = 5.0 * 100.0 * 6
    assert abs(added - expected) < 4 * np.sqrt(expected)
    assert max(t.max() for t in out.ticks) < 100000


def test_merged_units_pool_spikes_and_empty_the_absorbed_unit():
    spikes = poisson_spikes()
    out = MergedUnits([(0, 4), (2, 5)]).apply(spikes)
    assert len(out.ticks[4]) == 0 and len(out.ticks[5]) == 0
    np.testing.assert_array_equal(out.ticks[0], np.sort(np.concatenate([spikes.ticks[0], spikes.ticks[4]])))
    assert out.count == spikes.count
    with pytest.raises(ValueError):
        MergedUnits([(0, 1), (1, 2)])


def test_rate_drift_reaches_each_units_final_gain_by_the_end():
    spikes = poisson_spikes(rate=200.0)
    scenario = RateDrift(0.5, 100.0, seed=3)
    out = scenario.apply(spikes)
    gains = scenario.gains(len(spikes.ticks))
    for old, new, gain in zip(spikes.ticks, out.ticks, gains):
        early = np.sum(new < 10000) / np.sum(old < 10000)
        late = np.sum(new >= 90000) / np.sum(old >= 90000)
        assert abs(early - 1.0) < 0.1 * max(1.0, gain)
        assert abs(late - gain) < 0.1 * max(1.0, gain)


def test_jitter_moves_spikes_by_about_the_sd():
    spikes = poisson_spikes(units=1, rate=1.0)
    out = TimingJitter(0.005, seed=1).apply(spikes)
    moved = np.sort(out.ticks[0]) - np.sort(spikes.ticks[0])
    assert 4.0 < moved.std() < 6.0
