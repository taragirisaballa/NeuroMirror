import numpy as np
import pytest

from neuromirror.clock import Schedule, chunks, wait_until


def test_due_times_follow_sample_index():
    schedule = Schedule(160.0)
    schedule.start(100.0)
    assert schedule.due(0) == 100.0
    assert schedule.due(160) == 101.0
    np.testing.assert_allclose(schedule.due([1, 2]), [100.00625, 100.0125])


def test_no_drift_over_a_long_run():
    schedule = Schedule(160.0)
    schedule.start(0.0)
    assert schedule.due(160 * 3600 * 10) == 36000.0


def test_speed_changes_spacing():
    schedule = Schedule(100.0, speed=2.0)
    schedule.start(0.0)
    assert schedule.due(100) == 0.5


def test_pause_shifts_later_samples():
    schedule = Schedule(100.0)
    schedule.start(0.0)
    schedule.pause(1.0)
    schedule.pause(1.5)
    schedule.resume(3.0)
    assert schedule.due(100) == 3.0
    schedule.resume(4.0)
    assert schedule.due(100) == 3.0


def test_due_needs_start():
    with pytest.raises(RuntimeError):
        Schedule(100.0).due(0)


@pytest.mark.parametrize("rate, speed", [(0, 1), (100, 0), (-1, 1)])
def test_bad_settings_are_rejected(rate, speed):
    with pytest.raises(ValueError):
        Schedule(rate, speed)


def test_chunks_cover_every_sample_once():
    assert list(chunks(25, 10)) == [(0, 10), (10, 20), (20, 25)]
    assert list(chunks(0, 10)) == []
    with pytest.raises(ValueError):
        list(chunks(10, 0))


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        self.now += 0.0001
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def test_wait_sleeps_in_short_steps_then_spins_until_deadline():
    clock = FakeClock()
    wait_until(0.1, clock, clock.sleep)
    assert clock.now >= 0.1
    assert clock.sleeps
    assert max(clock.sleeps) <= 0.001
    assert clock.now - 0.1 < 0.001


def test_wait_returns_at_once_when_late():
    clock = FakeClock()
    clock.now = 5.0
    wait_until(1.0, clock, clock.sleep)
    assert clock.sleeps == []
