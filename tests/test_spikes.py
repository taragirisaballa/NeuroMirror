import numpy as np
import pytest

from neuromirror.session_replay import WATERMARK
from neuromirror.spikes import LiveBinner, bin_counts, incomplete_bins, without_lost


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


def lossy_rows(ticks, units, first, last, period, lost):
    rows, at = [], 0
    for k, lo in enumerate(range(first, last, period)):
        hi = min(lo + period, last)
        packet = []
        while at < len(ticks) and ticks[at] < hi:
            packet.append((units[at], ticks[at]))
            at += 1
        if not lost[k]:
            rows += packet + [(WATERMARK, hi)]
    return np.array(rows, dtype=float)


@pytest.mark.parametrize("period,width,first", [(7, 5, 0), (10, 20, 3), (20, 20, 0)])
def test_lost_periods_give_the_same_bins_and_flags_live_and_offline(period, width, first):
    ticks, units = random_spikes(n=6000, last=20000)
    ticks = ticks + first
    last = first + 20000
    lost = np.random.default_rng(period).uniform(size=-(-(last - first) // period)) < 0.15
    lost[-1] = False
    binner = LiveBinner(5, width, first, period)
    live = binner.push(lossy_rows(ticks, units, first, last, period, lost))
    t, u = without_lost(ticks, units, lost, first, period)
    offline = bin_counts(t, u, 5, width, first, last)
    np.testing.assert_array_equal(live, offline[: len(live)])
    assert len(live) == len(offline)
    np.testing.assert_array_equal(~np.array(binner.complete), incomplete_bins(lost, first, period, width, len(offline)))
    assert binner.late == 0 and len(binner.gaps) == np.sum(np.diff(np.concatenate([[0], lost.astype(int)])) == 1)


def test_binner_without_a_period_reports_no_gaps():
    ticks, units = random_spikes()
    lost = np.zeros(1000, dtype=bool)
    lost[10:20] = True
    binner = LiveBinner(5, 5, 0)
    binner.push(lossy_rows(ticks, units, 0, 10000, 10, lost))
    assert binner.gaps == [] and all(binner.complete)
