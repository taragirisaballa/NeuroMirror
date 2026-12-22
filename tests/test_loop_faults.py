import numpy as np

from neuromirror.closed_loop import ClosedLoop
from neuromirror.loop_faults import (AddedDelay, DeadUnits, FalseSpikes, Fault, FaultSet, MergedUnits, MissedSpikes,
                                     PacketLoss, RateDrift, drift_gains, random_pairs)
from neuromirror.tasks import GridTask
from neuromirror.user import SimulatedUser
from test_closed_loop import START, sequence, tuned_encoder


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
