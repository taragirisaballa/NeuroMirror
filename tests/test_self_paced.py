import numpy as np
import pytest

from neuromirror.self_paced import (CusumTrigger, DwellTrigger, run_trigger, score_commands,
                                    window_ends, window_labels)


class Event:
    def __init__(self, onset, duration, label):
        self.onset, self.duration, self.label = onset, duration, label


EVENTS = [Event(0.0, 4.0, "T0"), Event(4.0, 4.0, "T1"), Event(8.0, 4.0, "T0"), Event(12.0, 4.0, "T2"),
          Event(16.0, 4.0, "T0")]


def test_windows_are_labelled_only_when_fully_inside_a_settled_period():
    ends = window_ends(200, 10, 5)
    labels = window_labels(ends, 10, 10.0, EVENTS, settle=0.5)
    for end, label in zip(ends, labels):
        start = (end - 10) / 10.0
        period = [e for e in EVENTS if e.onset + 0.5 <= start and end / 10.0 <= e.onset + e.duration]
        assert label == ({"T0": 0, "T1": 1, "T2": 2}[period[0].label] if period else -1)
    assert set(labels) == {-1, 0, 1, 2}


def test_cusum_ignores_a_spike_but_fires_on_sustained_evidence():
    rest, left = np.array([0.8, 0.1, 0.1]), np.array([0.2, 0.7, 0.1])
    trigger = CusumTrigger(threshold=3.0, refractory=2)
    stream = [rest] * 5 + [left] + [rest] * 5 + [left] * 4 + [left] * 3
    fired = [trigger.step(p) for p in stream]
    assert fired[:11] == [None] * 11
    first = next(i for i, f in enumerate(fired) if f is not None)
    assert fired[first] == 1 and first == 13
    assert fired[first + 1 : first + 3] == [None, None]


def test_dwell_needs_consecutive_steps():
    trigger = DwellTrigger(0.6, dwell=3)
    high, low = np.array([0.1, 0.1, 0.8]), np.array([0.8, 0.1, 0.1])
    assert [trigger.step(p) for p in (high, high, low, high, high, high)] == [None] * 5 + [2]


def test_scoring_counts_hits_wrong_commands_and_false_alarms():
    commands = [(1.0, 1), (5.0, 1), (6.0, 2), (13.0, 1), (17.5, 2)]
    result = score_commands(commands, EVENTS, duration=20.0, grace=1.0)
    assert (result["tasks"], result["hits"], result["wrong"], result["false"]) == (2, 1, 1, 2)
    assert result["delays"] == [1.0]
    assert result["rest_minutes"] == pytest.approx((20 - 10) / 60)


def test_run_trigger_stamps_commands_with_their_time():
    probabilities = [np.array([0.1, 0.1, 0.8])] * 3
    assert run_trigger(DwellTrigger(0.5, dwell=2), probabilities, [1.0, 1.25, 1.5]) == [(1.25, 2)]
