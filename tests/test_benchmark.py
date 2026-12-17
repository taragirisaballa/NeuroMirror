import numpy as np
import pytest

from neuromirror.benchmark import (BAD_CHANNELS, CHEATS, NETWORK, compare, corrupt, make_folds, run_benchmark,
                                   self_paced, stream_runs)
from neuromirror.datasets import Run
from neuromirror.decoders import SENSORIMOTOR, BandPowerDecoder, RecenteredDecoder
from neuromirror.recording import Channel, Event
from neuromirror.report import assess, loss_level, render

RATE = 160.0
NAMES = SENSORIMOTOR + ["Fz", "Pz", "Oz"]


class Synthetic:
    name = "synthetic"
    rate = RATE
    classes = {"T1": 0, "T2": 1}
    states = {"T0": 0, "T1": 1, "T2": 2}

    def __init__(self, subjects=4, runs=2, seconds=60):
        self.count, self.n_runs, self.seconds = subjects, runs, seconds

    def subjects(self):
        return list(range(1, self.count + 1))

    def runs(self, subject):
        out = []
        for r in range(self.n_runs):
            rng = np.random.default_rng([subject, r])
            n = round(self.seconds * RATE)
            data = rng.normal(0, 10e-6, (len(NAMES), n))
            t = np.arange(n) / RATE
            events = []
            for k, onset in enumerate(np.arange(0.0, self.seconds - 4.2, 4.2)):
                label = "T0" if k % 2 == 0 else ("T1", "T2")[(k // 2) % 2]
                events.append(Event(float(onset), 4.1, label))
                if label != "T0":
                    side = NAMES.index("C4" if label == "T1" else "C3")
                    span = (t >= onset) & (t < onset + 4.1)
                    data[side, span] += 15e-6 * np.sin(2 * np.pi * 11 * t[span])
            channels = [Channel(c, c, "eeg", "V") for c in NAMES]
            out.append(Run(subject, r, subject * 100 + r, RATE, channels, events, data))
        return out


@pytest.mark.parametrize("decoder", [BandPowerDecoder(), RecenteredDecoder(), RecenteredDecoder(repair=True)])
def test_live_decoders_match_their_offline_reference(decoder):
    task = Synthetic()
    fitted = decoder.fit([decoder.prepare(task.runs(s), task) for s in (2, 3, 4)])
    runs = task.runs(1)
    offline = decoder.offline(fitted, decoder.prepare(runs, task))
    for chunks in (10, [1, 7, 50, 3]):
        live = decoder.live_outputs(stream_runs(decoder.stream(fitted, NAMES, task), runs, chunks), task.classes)
        assert live["trials"] == offline["trials"]
        assert compare({1: (live, offline)})["different"] == []
    assert len(offline["trials"]) == 14
    assert bool(offline["windows"]) == decoder.self_paced


def test_conditions_are_reproducible_and_leave_clean_data_alone():
    task = Synthetic(seconds=90)
    runs = task.runs(1)
    assert corrupt(runs, "clean", task) is runs
    for name in ("blinks 150 uV", "C3 flat at 60 s", "blinks mostly on one class 150 uV"):
        a, b = corrupt(runs, name, task), corrupt(runs, name, task)
        assert not np.array_equal(a[0].data, runs[0].data)
        np.testing.assert_array_equal(a[0].data, b[0].data)
    flat = corrupt(runs, "C3 flat from start", task)[0].data[NAMES.index("C3")]
    assert np.ptp(flat) < 1e-9
    assert corrupt(runs, next(iter(NETWORK)), task) is runs


def test_network_loss_reaches_the_decoder_as_gaps():
    task, decoder = Synthetic(), RecenteredDecoder()
    fitted = decoder.fit([decoder.prepare(task.runs(s), task) for s in (2, 3)])
    live = stream_runs(decoder.stream(fitted, NAMES, task), task.runs(1)[:1],
                       network=NETWORK["loss 10%, 50 ms bursts"])
    assert live.gaps and live.buffer.count == task.runs(1)[0].n_samples


@pytest.mark.parametrize("trials", [None, {s: 40 + s % 3 for s in range(1, 21)}])
def test_folds_test_every_subject_exactly_once(trials):
    folds = make_folds(list(range(1, 21)), trials, k=5)
    tested = [s for _, test in folds for s in test]
    assert sorted(tested) == list(range(1, 21))
    assert all(not set(train) & set(test) for train, test in folds)


def test_compare_catches_a_changed_decision_or_probability():
    a = {"trials": [(0, 1), (1, 1)], "windows": [(0, 40, np.array([0.5, 0.3, 0.2]))]}
    b = {"trials": [(0, 1), (1, 0)], "windows": a["windows"]}
    c = {"trials": a["trials"], "windows": [(0, 40, np.array([0.5, 0.3 + 1e-6, 0.2]))]}
    assert compare({1: (a, a)})["different"] == []
    assert compare({1: (a, b)})["different"] == [1]
    assert compare({1: (a, c)})["different"] == [1]


def test_self_paced_thresholds_respect_the_target_on_training_subjects():
    rng = np.random.default_rng(0)
    runs = {}
    for s in range(1, 7):
        times = np.arange(1.0, 120.0, 0.25)
        proba = rng.dirichlet([4, 1, 1], len(times))
        events = [Event(float(o), 4.0, ("T0", "T1", "T2")[k % 3]) for k, o in enumerate(range(0, 116, 4))]
        runs[s] = [{"proba": proba, "times": times, "events": events, "duration": 120.0}]
    folds = make_folds(sorted(runs), k=3)
    results = self_paced(runs, folds, Synthetic.states)
    assert set(results) == {"0.5 per minute", "1 per minute", "2 per minute"}
    low, high = results["0.5 per minute"]["thresholds"], results["2 per minute"]["thresholds"]
    assert all(a >= b for a, b in zip(low, high))


def test_loss_levels_follow_the_stated_rules():
    assert loss_level({"mean": -0.003, "ci95": (-0.006, -0.001)}) == "no loss"
    assert loss_level({"mean": -0.04, "ci95": (-0.08, 0.001)}) == "no loss"
    assert loss_level({"mean": -0.03, "ci95": (-0.05, -0.01)}) == "small loss"
    assert loss_level({"mean": -0.08, "ci95": (-0.10, -0.06)}) == "large loss"


def test_benchmark_runs_end_to_end_on_a_small_dataset():
    task = Synthetic(subjects=6, runs=2, seconds=40)
    report = run_benchmark(task, RecenteredDecoder(), workers=2, lsl_subjects=(1,), speeds=(), n_folds=3,
                           conditions=["blinks 150 uV", list(BAD_CHANNELS)[1], "loss 5%, 50 ms bursts"],
                           cheats=[list(CHEATS)[1]], log=lambda m: None)
    assert report["subjects"] == 6 and report["chance"] == 0.5
    assert all(not c["different"] for c in report["checks"].values())
    assert report["checks"]["chunks of 1 == chunks of 10"]["subjects"] == 1
    assert set(report["conditions"]) == {"blinks 150 uV", list(BAD_CHANNELS)[1], "loss 5%, 50 ms bursts"}
    assert report["offline accuracy"] == {s: v for s, v in report["offline accuracy"].items()}
    assert assess(report)[0][1] == "pass"
    assert render(report).startswith("# Live-readiness report")
