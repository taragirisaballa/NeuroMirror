import numpy as np
import pytest

from neuromirror.session_replay import WATERMARK
from neuromirror.spikes import LiveBinner, bin_counts


def stream_rows(ticks, units, first, last, period):
    rows = []
    at = 0
    for lo in range(first, last, period):
        hi = min(lo + period, last)
        while at < len(ticks) and ticks[at] < hi:
            rows.append((units[at], ticks[at]))
            at += 1
        rows.append((WATERMARK, hi))
    return np.array(rows, dtype=float)


def random_spikes(n=3000, units=5, last=10000, seed=0):
    rng = np.random.default_rng(seed)
    ticks = np.sort(rng.integers(0, last, n))
    return ticks, rng.integers(0, units, n)


def test_bins_are_half_open_on_integer_ticks():
    counts = bin_counts(np.array([0, 4, 5, 9, 10]), np.array([0, 0, 0, 1, 1]), 2, 5, 0, 15)
    assert counts.tolist() == [[2, 0], [1, 1], [0, 1]]


def test_partial_last_bin_is_dropped():
    assert bin_counts(np.array([0, 12]), np.array([0, 0]), 1, 5, 0, 13).tolist() == [[1], [0]]


@pytest.mark.parametrize("period", [1, 7, 10, 333])
@pytest.mark.parametrize("chunk", [1, 13, 10**6])
def test_live_bins_match_offline_for_any_period_and_chunking(period, chunk):
    ticks, units = random_spikes()
    rows = stream_rows(ticks, units, 0, 10000, period)
    binner = LiveBinner(5, 5, 0)
    live = np.vstack([binner.push(rows[i : i + chunk]) for i in range(0, len(rows), chunk)])
    np.testing.assert_array_equal(live, bin_counts(ticks, units, 5, 5, 0, 10000))
    assert binner.late == 0


def test_bin_waits_for_the_watermark_not_the_next_spike():
    binner = LiveBinner(1, 5, 0)
    assert binner.push([(0, 1)]).shape == (0, 1)
    assert binner.push([(WATERMARK, 4)]).shape == (0, 1)
    assert binner.push([(WATERMARK, 5)]).tolist() == [[1.0]]
    assert binner.push([(WATERMARK, 15)]).tolist() == [[0.0], [0.0]]


def test_spike_after_its_bin_closed_is_counted_as_late():
    binner = LiveBinner(1, 5, 0)
    binner.push([(WATERMARK, 10)])
    binner.push([(0, 3)])
    assert binner.late == 1


def test_offset_start_tick():
    ticks, units = random_spikes()
    rows = stream_rows(ticks[ticks >= 1003], units[ticks >= 1003], 1003, 10000, 20)
    live = LiveBinner(5, 5, 1003).push(rows)
    np.testing.assert_array_equal(live, bin_counts(ticks, units, 5, 5, 1003, 10000))
