from types import SimpleNamespace

import numpy as np
import pytest

from neuromirror.closed_loop import ClosedLoop
from neuromirror.encoding import EncodingModel
from neuromirror.kinematics import r2
from neuromirror.loop_faults import (FAULTS, AddedDelay, CursorChange, DeadUnits, Distracted, FalseSpikes, Fault,
                                     FaultSet, LinkLoss, MergedUnits, MissedSpikes, NoiseBursts, PacketLoss, RateDrift,
                                     ShuffledUnits, SlowLoss, SpikeJitter, StuckUnits, Tired, TuningDrift, TwoState,
                                     check_fault, drift_gains, random_pairs)
from neuromirror.tasks import GridTask
from neuromirror.user import SimulatedUser
from test_closed_loop import START, calibrate, sequence, tuned_encoder


def many(fault, counts, steps, seed=0):
    rng = np.random.default_rng(seed)
    return np.array([fault.counts(s, counts, rng) for s in steps])


def test_dead_units_go_silent_at_onset_and_others_are_untouched():
    counts = np.arange(1, 6)
    fault = DeadUnits([1, 3], onset_step=10)
    np.testing.assert_array_equal(fault.counts(9, counts, None), counts)
    np.testing.assert_array_equal(fault.counts(10, counts, None), [1, 0, 3, 0, 5])


def test_missed_and_false_spikes_change_the_mean_by_the_right_amount():
    counts = np.full(4, 10)
    np.testing.assert_allclose(many(MissedSpikes(0.3), counts, range(20000)).mean(), 7.0, rtol=0.01)
    np.testing.assert_allclose(many(FalseSpikes(5.0), counts, range(20000)).mean(), 10.1, rtol=0.01)


def test_merging_moves_spikes_into_the_first_unit():
    counts = np.array([1, 2, 3, 4])
    np.testing.assert_array_equal(MergedUnits([(0, 3)]).counts(0, counts, None), [5, 2, 3, 0])
    pairs = random_pairs(10, 3, np.random.default_rng(1))
    assert len({u for p in pairs for u in p}) == 6


def test_drift_ramps_each_unit_to_its_own_gain():
    gains = np.array([0.5, 2.0])
    fault = RateDrift(gains, ramp_steps=100, spread=0.5)
    np.testing.assert_allclose(fault.gain(0), [1.0, 1.0])
    np.testing.assert_allclose(fault.gain(50), np.sqrt(gains))
    np.testing.assert_allclose(fault.gain(300), gains)
    np.testing.assert_allclose(many(fault, np.full(2, 10), [300] * 20000).mean(axis=0), [5.0, 20.0], rtol=0.01)
    spread = np.log(drift_gains(20000, 0.5, np.random.default_rng(2))).std()
    assert abs(spread - 0.5) < 0.01


def test_packet_loss_loses_about_the_requested_fraction_in_bursts():
    fault = PacketLoss(0.1, steps=50000, burst=0.1, seed=3)
    lost = np.array([fault.lost(s) for s in range(50000)])
    assert abs(lost.mean() - 0.1) < 0.02
    runs = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], lost.astype(int), [0]]))))[::2]
    assert runs.mean() > 3
    assert not fault.lost(10 ** 6)


def loop(fault, decoder=None, seed=0):
    rng = np.random.default_rng(seed)
    return ClosedLoop(SimulatedUser(rng=rng), tuned_encoder().live(rng), GridTask(sequence(20, seed)), START,
                      decoder=decoder, fault=fault)


def test_added_delay_holds_each_decoded_velocity_back():
    log = loop(AddedDelay(0.1)).run(200)
    moved = np.diff(log["cursor"], axis=0) / 0.02
    np.testing.assert_allclose(moved[:5], 0.0)
    edge = (np.abs(log["cursor"][1:, 0]) >= 0.06 - 1e-12) | (log["cursor"][1:, 1] <= 1e-12) | (log["cursor"][1:, 1] >= 0.12 - 1e-12)
    inside = ~edge[5:]
    assert inside.mean() > 0.9
    np.testing.assert_allclose(moved[5:][inside], log["decoded"][:-6][inside], atol=1e-12)


def test_lost_bins_reach_a_gap_aware_decoder_as_missing_and_a_plain_one_as_silence():
    class Recorder:
        def __init__(self, aware):
            self.calls = []
            if aware:
                self.missing = lambda row: self.calls.append(("missing", row.sum())) or np.zeros(2)

        def step(self, row):
            self.calls.append(("step", row.sum()))
            return np.zeros(2)

    fault = PacketLoss(0.3, steps=500, seed=4)
    for aware in (True, False):
        decoder = Recorder(aware)
        log = loop(fault, decoder).run(500)
        lost = log["lost"]
        assert lost.any() and not lost.all()
        kinds = np.array([k for k, _ in decoder.calls])
        if aware:
            assert ((kinds == "missing") == lost).all()
        else:
            assert (kinds == "step").all()
            assert all(total == 0 for (_, total), gone in zip(decoder.calls, lost) if gone)


def test_changing_the_delay_mid_session_holds_back_or_drops_stale_commands():
    class Switchable(Fault):
        delay_steps = 0

    class Counter:
        def __init__(self):
            self.n = 0

        def step(self, counts):
            self.n += 1
            return np.array([float(self.n), 0.0])

    fault = Switchable()
    loop = ClosedLoop(SimulatedUser(rng=np.random.default_rng(0)), tuned_encoder().live(np.random.default_rng(0)),
                      GridTask(sequence(20, 0)), START, decoder=Counter(), fault=fault, keep_log=False)
    applied = []
    for step in range(30):
        fault.delay_steps = 5 if 10 <= step < 20 else 0
        applied.append(loop.step()["applied"][0])
    assert applied[:10] == list(range(1, 11))
    assert applied[10:15] == [0.0] * 5
    assert applied[15:20] == list(range(11, 16))
    assert applied[20:] == list(range(21, 31))
    assert loop.log["cursor"] == []


def test_a_fault_set_runs_each_fault_on_its_own_clock():
    faults = FaultSet()
    faults.add("dead", DeadUnits([0], onset_step=5), start=10)
    rng = np.random.default_rng(0)
    ones = np.ones(3, dtype=int)
    assert faults.counts(14, ones, rng)[0] == 1 and faults.counts(15, ones, rng)[0] == 0
    loss = PacketLoss(0.3, 200, seed=3)
    faults.add("loss", loss, start=50)
    assert [faults.lost(50 + k) for k in range(150)] == [bool(x) for x in loss.mask[:150]]
    assert not any(faults.lost(k) for k in range(50))
    faults.add("delay", AddedDelay(0.1), start=0)
    faults.add("more delay", AddedDelay(0.04), start=0)
    assert faults.delay_steps == 7
    faults.remove("delay")
    assert faults.delay_steps == 2 and list(faults.active) == ["dead", "loss", "more delay"]


def test_faults_do_nothing_before_their_own_start():
    loss = PacketLoss(0.5, 100, seed=1)
    assert loss.mask[-20:].any() and not any(loss.lost(k) for k in range(-20, 0))
    drift = RateDrift(np.array([4.0, 0.25]), 10, 1.0)
    np.testing.assert_allclose(drift.gain(-5), [1.0, 1.0])
    np.testing.assert_allclose(drift.gain(5), [2.0, 0.5])


class Source:
    n_units = 50
    encoder = SimpleNamespace(channel=np.arange(50))

    def ranking(self):
        return np.arange(50)[::-1]

    def ceiling(self):
        return np.arange(50) % 7


def switched(key, strength, step=0, faults=None, seed=0):
    faults = FaultSet() if faults is None else faults
    faults.switch({"type": "fault", "id": key, "on": True, "strength": strength}, Source(), seed, step)
    return faults


def test_raising_a_slider_adds_to_the_same_fault_instead_of_redrawing_it():
    for key, low, high in (("top-units", 5, 12), ("random-units", 0.2, 0.5), ("stuck-units", 0.1, 0.3),
                           ("shuffled-units", 0.1, 0.4)):
        faults = switched(key, low, step=30)
        few = set(faults.active[key][0].units)
        switched(key, high, step=900, faults=faults)
        many_units = set(faults.active[key][0].units)
        assert few < many_units and faults.active[key][1] == 30 and faults.strengths[key] == high
    faults = switched("rate-drift", 0.5)
    before = faults.active["rate-drift"][0].log_gains
    switched("rate-drift", 1.0, step=400, faults=faults)
    np.testing.assert_allclose(faults.active["rate-drift"][0].log_gains, 2 * before)
    pairs = switched("merged-units", 4).active["merged-units"][0].pairs
    assert switched("merged-units", 9).active["merged-units"][0].pairs[:4] == pairs


def test_switching_reports_whether_anything_changed():
    faults = FaultSet()
    on = {"type": "fault", "id": "delay", "on": True}
    off = {**on, "on": False}
    assert not faults.switch(off, Source(), 0, 0)
    assert faults.switch(on, Source(), 0, 5) and faults.strengths == {"delay": 100} and faults.delay_steps == 5
    assert not faults.switch(on, Source(), 0, 6) and not faults.switch({**on, "strength": 100}, Source(), 0, 6)
    assert faults.switch({**on, "strength": 200}, Source(), 0, 7) and faults.delay_steps == 10
    assert not faults.switch(on, Source(), 0, 8) and faults.delay_steps == 10
    assert faults.active["delay"][1] == 5
    assert faults.switch(off, Source(), 0, 9) and faults.active == {} and faults.strengths == {}


def test_every_fault_is_harmless_at_zero_and_works_at_both_ends_of_its_slider():
    counts = np.random.default_rng(0).poisson(1.0, 50)
    for key, spec in FAULTS.items():
        assert spec.low <= spec.default <= spec.high
        for strength in (spec.low, spec.default, spec.high, 1 if key == "cursor-gain" else 0):
            check_fault({"type": "fault", "id": key, "on": True, "strength": strength})
            faults, rng = switched(key, strength), np.random.default_rng(1)
            pushed = np.array([0.1, 0.05])
            for step in range(200):
                seen = faults.counts(step, counts, rng)
                assert seen.shape == counts.shape and seen.dtype == np.int64 and (seen >= 0).all()
                faults.lost(step), faults.turn(step), faults.user(step), faults.array(step)
                assert np.isfinite(faults.motion(step, pushed)).all()
        np.testing.assert_array_equal(seen, counts, err_msg=key)
        assert not any(switched(key, strength).lost(k) for k in range(500))
        assert faults.user(10**5) == (0.0, 0.0) and faults.delay_steps == 0
        np.testing.assert_allclose(faults.motion(10**5, pushed), pushed)
        assert faults.turn(10**5) is None or not faults.turn(10**5).any()
        rest = {"shrink": 1.0, "loudness": 1.0, "heard": np.arange(50), "mistakes": 0.0}
        assert all(np.all(value == rest[name]) for name, value in faults.array(10**5).items())


def test_bad_strengths_are_refused():
    def refused(**command):
        with pytest.raises(ValueError):
            check_fault({"type": "fault", "id": "missed-spikes", "on": True, **command})
    for strength in (-0.1, 1.1, float("nan"), float("inf"), True, "0.3", None, [0.3]):
        refused(strength=strength)
    refused(on=False, strength=0.3)
    refused(id="top-units", strength=2.5)
    refused(id="merged-units", strength=61)
    refused(id="nothing")
    check_fault({"type": "fault", "id": "cursor-turn", "on": True, "strength": -90})


def test_the_link_drops_the_same_packets_as_the_network_fault_it_replaces():
    for loss, burst in ((0.1, 0.05), (0.3, 0.5), (0.5, 1.0)):
        ours, theirs = LinkLoss(loss, burst, seed=4), PacketLoss(loss, 20000, burst=burst, seed=4)
        theirs_draws = TwoState(loss, burst / 0.02, 4, block=20000)
        assert [theirs_draws(k) for k in range(20000)] == theirs.mask.tolist()
        assert abs(np.mean([ours.lost(k) for k in range(150000)]) - loss) < 0.03


def test_the_link_keeps_dropping_packets_past_its_first_hour_and_at_high_loss():
    link = LinkLoss(0.95, seed=1)
    assert not link.lost(-1)
    lost = np.array([link.lost(k) for k in range(170000, 250000)])
    assert abs(lost.mean() - 0.95) < 0.01
    with pytest.raises(ValueError):
        link.lost(10)


def test_outages_are_as_common_as_asked_but_last_about_a_second():
    fault = switched("outages", 0.1).active["outages"][0]
    down = np.array([fault.lost(k) for k in range(180000)])
    lengths = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], down.astype(int), [0]]))))[::2]
    assert abs(down.mean() - 0.1) < 0.02 and abs(lengths.mean() - 50) < 8


def test_units_die_one_by_one_until_the_share_is_reached():
    fault = SlowLoss(np.random.default_rng(0).permutation(50), 0.4, 6000)
    dead = [(fault.counts(k, np.ones(50, dtype=int), None) == 0).sum() for k in (0, 1500, 3000, 6000, 50000)]
    assert dead == [0, 5, 10, 20, 20]
    assert set(fault.dead(1500)) < set(fault.dead(3000))


def test_shuffling_keeps_every_spike_but_moves_it_to_another_unit():
    counts = np.arange(50)
    fault = ShuffledUnits([3, 10, 7])
    after = fault.counts(0, counts, None)
    assert after[10] == 3 and after[7] == 10 and after[3] == 7 and after.sum() == counts.sum()
    np.testing.assert_array_equal(np.delete(after, [3, 7, 10]), np.delete(counts, [3, 7, 10]))
    np.testing.assert_array_equal(counts, np.arange(50))


def test_noise_bursts_hit_every_unit_at_once_as_often_as_asked():
    fault, rng, zero = NoiseBursts(12, seed=2), np.random.default_rng(0), np.zeros(50, dtype=int)
    rows = np.array([fault.counts(k, zero, rng) for k in range(90000)])
    hit = rows.any(axis=1)
    starts = (np.diff(np.concatenate([[0], hit.astype(int)])) == 1).sum()
    assert abs(starts / 30 - 12) < 1.5 and abs(rows[hit].mean() - 2.0) < 0.05


def test_saturated_units_sit_at_their_ceiling():
    after = StuckUnits([1, 4], np.array([9, 8, 7, 6, 5])).counts(0, np.zeros(5, dtype=int), None)
    np.testing.assert_array_equal(after, [0, 8, 0, 0, 5])


def test_jitter_delays_spikes_without_losing_any():
    fault, rng = SpikeJitter(0.1), np.random.default_rng(0)
    pulse = np.full(200, 20)
    out = np.array([fault.counts(k, pulse if k == 0 else np.zeros(200, dtype=int), rng) for k in range(60)])
    assert out.sum() == 4000
    mean_bins = (out.sum(axis=1) * np.arange(60)).sum() / 4000
    assert abs(mean_bins - 5 * np.sqrt(2 / np.pi)) < 0.15
    faults = switched("spike-jitter", 100)
    first = faults.counts(0, np.full(50, 20), rng).sum()
    switched("spike-jitter", 20, step=1, faults=faults)
    later = sum(faults.counts(k, np.zeros(50, dtype=int), rng).sum() for k in range(1, 60))
    assert first < 1000 and first + later == 1000


def test_cursor_faults_scale_and_turn_the_velocity_left():
    np.testing.assert_allclose(CursorChange(gain=0.5).motion(0, np.array([0.2, 0.1])), [0.1, 0.05])
    np.testing.assert_allclose(CursorChange(degrees=90).motion(0, np.array([1.0, 0.0])), [0.0, 1.0], atol=1e-12)
    faults = switched("cursor-gain", 0.5)
    switched("cursor-turn", 90, faults=faults)
    np.testing.assert_allclose(faults.motion(0, np.array([1.0, 0.0])), [0.0, 0.5], atol=1e-12)


def test_turning_the_tuning_moves_each_units_preferred_direction():
    encoder = tuned_encoder()
    angles = np.linspace(-1.5, 1.5, 60)
    ways = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    speed = 0.1

    def preferred(turn):
        rates = []
        for way in ways:
            f = np.array([[speed * np.cos(way), speed * np.sin(way), speed, 0.0, 0.06]])
            rates.append(encoder.log_rates(f)[0] + (encoder.turned(f[0], turn) if turn is not None else 0))
        return ways[np.argmax(rates, axis=0)]

    moved = np.angle(np.exp(1j * (preferred(angles) - preferred(None))))
    np.testing.assert_allclose(moved, angles, atol=0.02)
    bare = EncodingModel()
    with pytest.raises(ValueError):
        bare.turned(np.zeros(5), angles)


def test_tuning_drift_ramps_up_to_each_units_own_angle():
    fault = TuningDrift([0.4, -1.0], 100)
    assert fault.turn(0) is None
    np.testing.assert_allclose(fault.turn(25), [0.1, -0.25])
    np.testing.assert_allclose(fault.turn(900), [0.4, -1.0])


def test_tuning_drift_reaches_the_spikes_in_the_loop():
    class Fixed(Fault):
        def turn(self, step):
            return np.full(60, np.pi)

    plain, flipped = loop(Fault()), loop(Fixed())
    a, b = plain.run(3000), flipped.run(3000)
    decoder = calibrate(tuned_encoder())
    assert r2(a["intended"], decoder.predict(a["counts"])) > 0.5
    flipped_guess = decoder.predict(b["counts"])
    assert np.corrcoef(b["intended"][:, 0], flipped_guess[:, 0])[0, 1] < -0.6


def test_a_tired_user_moves_slower_and_recovers_fully():
    user = SimulatedUser(tremor=0.01, max_speed=0.4, lapse=0.1)
    before = {k: v for k, v in vars(user).items() if isinstance(v, (int, float))}
    user.impair(0.5, 0.2)
    assert (user.stiffness, user.damping, user.max_speed, user.effort) == (15.0, 7.5, 0.2, 0.2)
    assert user.tremor == 0.015 and user.lapse == pytest.approx(0.28)
    user.impair(0.0, 0.0)
    assert {k: v for k, v in vars(user).items() if isinstance(v, (int, float))} == before

    def reach_time(fault):
        return np.mean([t["steps"] for t in run_trials(fault)])

    def run_trials(fault):
        session = loop(fault)
        session.run(20000)
        return session.task.trials

    assert reach_time(Tired(0.5, 1)) > 1.3 * reach_time(Fault())
    assert reach_time(Distracted(1.0)) > reach_time(Fault()) + 0.8 * 50


def test_user_faults_leave_a_user_without_them_alone():
    class Person:
        dt, last_estimate = 0.02, np.zeros(2)

        def step(self, cursor, target, bounds=None):
            return np.array([0.05, 0.0])

    session = ClosedLoop(Person(), tuned_encoder().live(np.random.default_rng(0)), GridTask(sequence(20, 0)), START,
                         fault=switched("tired-user", 0.8))
    assert np.allclose(session.run(50)["intended"], [0.05, 0.0])
