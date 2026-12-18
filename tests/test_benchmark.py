import numpy as np
import pytest

from neuromirror.benchmark import (BAD_CHANNELS, CHEATS, NETWORK, compare, corrupt, make_folds, run_benchmark,
                                   self_paced, stream_runs, trial_accuracy)
from neuromirror.datasets import Run
from neuromirror.decoders import SENSORIMOTOR, BandPowerDecoder, ErpDecoder, RecenteredDecoder
from neuromirror.recording import Channel, Event
from neuromirror.report import assess, loss_level, render
from neuromirror.speller import choices, inquiries, letter_report, same_letters, spell, wolpaw

RATE = 160.0
NAMES = SENSORIMOTOR + ["Fz", "Pz", "Oz"]


class Synthetic:
    name = "synthetic"
    rate = RATE
    classes = {"T1": 0, "T2": 1}
    states = {"T0": 0, "T1": 1, "T2": 2}

    def __init__(self, subjects=4, runs=2, seconds=60, jitter=0.0, states=True, rate=RATE, ties=False):
        self.count, self.n_runs, self.seconds, self.jitter = subjects, runs, seconds, jitter
        self.rate, self.ties = rate, ties
        if not states:
            self.states = None

    def subjects(self):
        return list(range(1, self.count + 1))

    def runs(self, subject):
        out = []
        for r in range(self.n_runs):
            rng = np.random.default_rng([subject, r])
            n = round(self.seconds * self.rate)
            data = rng.normal(0, 10e-6, (len(NAMES), n))
            t = np.arange(n) / self.rate
            events = []
            for k, onset in enumerate(np.arange(0.0, self.seconds - 4.2, 4.2) + self.jitter):
                onset += 0.0013 * (k % 5) * bool(self.jitter)
                if self.ties:
                    onset = round(onset * self.rate) / self.rate + 0.5 / self.rate
                label = "T0" if k % 2 == 0 else ("T1", "T2")[(k // 2) % 2]
                events.append(Event(float(onset), 4.1, label))
                if label != "T0":
                    side = NAMES.index("C4" if label == "T1" else "C3")
                    span = (t >= onset) & (t < onset + 4.1)
                    data[side, span] += 15e-6 * np.sin(2 * np.pi * 11 * t[span])
            channels = [Channel(c, c, "eeg", "V") for c in NAMES]
            out.append(Run(subject, r, subject * 100 + r, self.rate, channels, events, data))
        return out


class SyntheticErp:
    name = "synthetic ERP"
    classes = {"nontarget": 0, "target": 1}
    states = None
    balanced = True
    saccade_hold = 0.3
    picks = ["Fz", "C3", "Cz", "C4", "Pz", "Oz"]

    def __init__(self, subjects=4, seconds=60, rate=RATE, jitter=0.0, ties=False):
        self.count, self.seconds, self.rate, self.jitter, self.ties = subjects, seconds, rate, jitter, ties

    def subjects(self):
        return list(range(1, self.count + 1))

    def runs(self, subject):
        rng = np.random.default_rng([subject, 7])
        n = round(self.seconds * self.rate)
        data = rng.normal(0, 10e-6, (len(NAMES), n))
        t = np.arange(n) / self.rate
        events = []
        for k, onset in enumerate(np.arange(1.0, self.seconds - 1.0, 0.25)):
            onset += self.jitter + 0.0013 * (k % 7) * bool(self.jitter)
            if self.ties:
                onset = round(onset * self.rate) / self.rate + 0.5 / self.rate
            label = "target" if k % 5 == 0 else "nontarget"
            events += [Event(float(onset), 0.2, label), Event(float(onset), 0.2, "A")]
            if label == "target":
                wave = 8e-6 * np.exp(-0.5 * ((t - onset - 0.3) / 0.05) ** 2)
                for name, weight in (("Cz", 0.6), ("Pz", 1.0), ("Oz", 0.7)):
                    data[NAMES.index(name)] += weight * wave
        channels = [Channel(c, c, "eeg", "V") for c in NAMES]
        return [Run(subject, 1, subject * 100 + 1, self.rate, channels, events, data)]


class SyntheticSpeller(SyntheticErp):
    name = "synthetic speller"
    inquiry_gap = 1.0
    letters = "ABCDEF"

    def __init__(self, subjects=4, inquiries=12, repetitions=4, size=4e-6, jitter=0.0021):
        super().__init__(subjects=subjects, jitter=jitter)
        self.inquiries, self.repetitions, self.size = inquiries, repetitions, size
        self.seconds = 1.0 + inquiries * (len(self.letters) * repetitions * 0.25 + 2.0) + 1.0

    def runs(self, subject):
        rng = np.random.default_rng([subject, 11])
        n = round(self.seconds * self.rate)
        data = rng.normal(0, 10e-6, (len(NAMES), n))
        t = np.arange(n) / self.rate
        events, onset = [], 1.0 + self.jitter
        for q in range(self.inquiries):
            target = self.letters[(q + subject) % len(self.letters)]
            if q == 1:
                target = None
            for _ in range(self.repetitions):
                for letter in rng.permutation(list(self.letters)):
                    label = "target" if letter == target else "nontarget"
                    events += [Event(float(onset), 0.2, label), Event(float(onset), 0.2, str(letter))]
                    if label == "target":
                        wave = self.size * np.exp(-0.5 * ((t - onset - 0.3) / 0.05) ** 2)
                        for name, weight in (("Cz", 0.6), ("Pz", 1.0), ("Oz", 0.7)):
                            data[NAMES.index(name)] += weight * wave
                    onset += 0.25
            onset += 2.0
        channels = [Channel(c, c, "eeg", "V") for c in NAMES]
        return [Run(subject, 1, subject * 100 + 1, self.rate, channels, events, data)]


def test_inquiries_follow_the_gaps_and_the_target_flashes():
    task = SyntheticSpeller()
    found = inquiries(task.runs(1)[0].events, task.classes, task.inquiry_gap)
    assert len(found) == 12 and all(len(q["flashes"]) == 24 for q in found)
    assert found[0]["target"] == "B" and found[1]["target"] is None
    assert {f["letter"] for f in found[0]["flashes"]} == set(task.letters)


def test_letters_add_up_evidence_and_itr_follows_wolpaw():
    flashes = [{"letter": c} for c in "ABCABC"]
    assert choices(flashes, [0.5, 1.0, -1.0, 0.8, -0.2, -1.0]) == ["A", "B", "B", "A", "A", "A"]
    assert wolpaw(1.0, 4) == 2.0 and wolpaw(0.25, 4) == 0.0 and wolpaw(0.1, 4) == 0.0
    assert abs(wolpaw(0.9, 10) - (np.log2(10) + 0.9 * np.log2(0.9) + 0.1 * np.log2(0.1 / 9))) < 1e-12


def test_speller_letters_are_accurate_and_live_matches_offline():
    task = SyntheticSpeller()
    decoder = ErpDecoder(picks=task.picks, rate=task.rate, trial=(0.0, 0.8))
    fitted = decoder.fit([decoder.prepare(task.runs(s), task) for s in (2, 3, 4)])
    runs = task.runs(1)
    meta = [{"events": r.events, "duration": r.n_samples / r.sampling_rate} for r in runs]
    offline = spell(decoder.offline(fitted, decoder.prepare(runs, task)), meta, task, decoder.stop)
    assert len(offline) == 11 and {q["candidates"] for q in offline} == {6}
    for chunks in (10, 1, [1, 7, 50, 3]):
        outputs = decoder.live_outputs(stream_runs(decoder.stream(fitted, NAMES, task), runs, chunks), task.classes)
        live = spell(outputs, meta, task, decoder.stop)
        assert same_letters({1: (live, offline)})["different"] == []
    report = letter_report({1: offline}, {1: meta}, task)
    curve = [report["curve"][k]["accuracy"]["mean"] for k in (1, 6, 12, 24)]
    assert report["chance"] == 1 / 6 and curve[-1] >= 0.9 and report["repetitions"] == 4
    assert curve[0] < curve[1] < curve[2] <= curve[3]
    assert report["curve"][24]["itr"]["mean"] > report["curve"][6]["itr"]["mean"] > 0


def test_benchmark_reports_letters_for_a_speller_and_not_for_motor_imagery():
    task = SyntheticSpeller(subjects=6)
    decoder = ErpDecoder(picks=task.picks, rate=task.rate, trial=(0.0, 0.8))
    report = run_benchmark(task, decoder, workers=2, lsl_subjects=(1,), speeds=(), n_folds=3, conditions=[],
                           cheats=[], log=lambda m: None)
    assert all(not c["different"] for c in report["checks"].values())
    assert report["checks"]["live letters == offline letters"]["subjects"] == 6
    assert report["checks"]["uneven chunks letters == chunks of 10"]["subjects"] == 1
    assert report["letters"]["curve"][24]["accuracy"]["mean"] >= 0.9
    assert "## Letters" in render(report) and ("Letters better than chance", "pass") in [r[:2] for r in assess(report)]
    plain = run_benchmark(Synthetic(subjects=6, seconds=40), RecenteredDecoder(), workers=2, lsl_subjects=(), speeds=(),
                          n_folds=3, conditions=[], cheats=[], log=lambda m: None)
    assert "letters" not in plain and not any("letters" in name for name in plain["checks"])


@pytest.mark.parametrize("variant", [{}, {"jitter": 0.0021}, {"rate": 125.0, "ties": True}])
def test_erp_decoder_matches_offline_with_dense_cues(variant):
    task = SyntheticErp(**variant)
    if variant.get("ties"):
        assert all(abs(e.onset * task.rate % 1 - 0.5) < 1e-9 for e in task.runs(1)[0].events)
    if variant.get("jitter"):
        onsets = [e.onset * task.rate % 1 for e in task.runs(1)[0].events]
        assert any(o > 0.5 for o in onsets) and any(0 < o < 0.5 for o in onsets)
    decoder = ErpDecoder(picks=task.picks, rate=task.rate, trial=(0.0, 0.8))
    fitted = decoder.fit([decoder.prepare(task.runs(s), task) for s in (2, 3, 4)])
    runs = task.runs(1)
    offline = decoder.offline(fitted, decoder.prepare(runs, task))
    assert len(offline["trials"]) == len(offline["windows"]) == 232
    assert trial_accuracy(offline, balanced=True) > 0.8
    for chunks in (10, 1, [1, 7, 50, 3]):
        live = decoder.live_outputs(stream_runs(decoder.stream(fitted, NAMES, task), runs, chunks), task.classes)
        assert all(p is not None for _, p in live["trials"])
        assert live["trials"] == offline["trials"]
        assert compare({1: (live, offline)})["different"] == []


def test_benchmark_scores_an_imbalanced_erp_task_with_balanced_accuracy():
    task = SyntheticErp(subjects=6, seconds=30)
    decoder = ErpDecoder(picks=task.picks, rate=task.rate, trial=(0.0, 0.8))
    report = run_benchmark(task, decoder, workers=2, lsl_subjects=(1,), speeds=(), n_folds=3,
                           conditions=["blinks 150 uV"], cheats=["blinks mostly on one class 150 uV"],
                           log=lambda m: None)
    assert report["metric"] == "balanced accuracy" and report["chance"] == 0.5
    assert all(not c["different"] for c in report["checks"].values())
    assert report["checks"]["uneven chunks == chunks of 10"]["subjects"] == 1
    assert report["clean"]["mean"] > 0.8
    assert "Clean balanced accuracy" in render(report)


def test_balanced_accuracy_does_not_reward_always_saying_the_common_class():
    outputs = {"trials": [(0, 0)] * 9 + [(1, 0)]}
    assert trial_accuracy(outputs) == 0.9
    assert trial_accuracy(outputs, balanced=True) == 0.5
    assert trial_accuracy({"trials": [(0, 0), (0, 1), (1, 1), (1, None)]}, balanced=True) == 0.625


def test_cue_locked_eye_artifacts_use_the_dataset_labels_and_do_not_pile_up():
    task = SyntheticErp()
    runs = task.runs(1)
    for name in ("cue blinks 150 uV", "blinks mostly on one class 150 uV"):
        assert np.abs(corrupt(runs, name, task)[0].data - runs[0].data).max() > 50e-6
    added = corrupt(runs, "saccades 50 uV", task)[0].data - runs[0].data
    assert 25e-6 < np.abs(added).max() <= 50e-6 + 1e-12


@pytest.mark.parametrize("decoder", [BandPowerDecoder(), RecenteredDecoder(), RecenteredDecoder(repair=True)])
def test_live_decoders_match_their_offline_reference(decoder):
    task = Synthetic()
    fitted = decoder.fit([decoder.prepare(task.runs(s), task) for s in (2, 3, 4)])
    runs = task.runs(1)
    prepared = decoder.prepare(runs, task, fitted) if decoder.calibrated else decoder.prepare(runs, task)
    offline = decoder.offline(fitted, prepared)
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


@pytest.mark.parametrize("repair", [False, True])
def test_benchmark_runs_end_to_end_on_a_small_dataset(repair):
    task = Synthetic(subjects=6, runs=2, seconds=40)
    report = run_benchmark(task, RecenteredDecoder(repair=repair), workers=2, lsl_subjects=(1,), speeds=(), n_folds=3,
                           conditions=["blinks 150 uV", list(BAD_CHANNELS)[1], "loss 5%, 50 ms bursts"],
                           cheats=[list(CHEATS)[1]], log=lambda m: None)
    assert report["subjects"] == 6 and report["chance"] == 0.5
    assert all(not c["different"] for c in report["checks"].values())
    assert report["checks"]["chunks of 1 == chunks of 10"]["subjects"] == 1
    assert set(report["conditions"]) == {"blinks 150 uV", list(BAD_CHANNELS)[1], "loss 5%, 50 ms bursts"}
    assert report["offline accuracy"] == {s: v for s, v in report["offline accuracy"].items()}
    assert assess(report)[0][1] == "pass"
    assert render(report).startswith("# Live-readiness report")


@pytest.mark.parametrize("decoder", [BandPowerDecoder(), RecenteredDecoder()])
def test_cues_between_samples_land_on_the_nearest_sample_live_and_offline(decoder):
    task = Synthetic(jitter=0.0021)
    onsets = [e.onset * RATE for e in task.runs(1)[0].events]
    assert any(o % 1 > 0.5 for o in onsets) and any(0 < o % 1 < 0.5 for o in onsets)
    fitted = decoder.fit([decoder.prepare(task.runs(s), task) for s in (2, 3, 4)])
    runs = task.runs(1)
    offline = decoder.offline(fitted, decoder.prepare(runs, task))
    for chunks in (10, [1, 7, 50, 3]):
        live = decoder.live_outputs(stream_runs(decoder.stream(fitted, NAMES, task), runs, chunks), task.classes)
        assert all(p is not None for _, p in live["trials"])
        assert compare({1: (live, offline)})["different"] == []


def test_datasets_without_rest_periods_skip_self_paced():
    task = Synthetic(states=False)
    decoder = RecenteredDecoder()
    fitted = decoder.fit([decoder.prepare(task.runs(s), task) for s in (2, 3)])
    assert fitted[1] is None
    live = decoder.live_outputs(stream_runs(decoder.stream(fitted, NAMES, task), task.runs(1)), task.classes)
    assert live["windows"] == [] and len(live["trials"]) == 14


def test_eye_artifacts_follow_the_dataset_classes():
    class Renamed(Synthetic):
        classes = {"T2": 0, "T1": 1}

    runs = Synthetic().runs(1)
    a = corrupt(runs, "saccades 100 uV", Synthetic())[0].data - runs[0].data
    b = corrupt(runs, "saccades 100 uV", Renamed())[0].data - runs[0].data
    np.testing.assert_allclose(a, -b)


@pytest.mark.parametrize("rate", [125.0, 250.0])
def test_trial_windows_match_live_at_rates_where_the_edges_fall_between_samples(rate):
    decoder = RecenteredDecoder(rate=rate, trial=(0.5, 3.5))
    live = decoder.stream((None, None), NAMES, Synthetic())
    assert (decoder.start, decoder.stop - decoder.start) == (live.offset, live.length)


def test_cues_exactly_halfway_between_samples_round_up_live_and_offline():
    task = Synthetic(rate=125.0, seconds=400, ties=True)
    decoder = BandPowerDecoder(rate=125.0)
    assert all(abs(e.onset * 125.0 % 1 - 0.5) < 1e-9 for e in task.runs(1)[0].events)
    fitted = decoder.fit([decoder.prepare(task.runs(s), task) for s in (2, 3, 4)])
    runs = task.runs(1)
    offline = decoder.offline(fitted, decoder.prepare(runs, task))
    for chunks in (10, [1, 7, 50, 3]):
        live = decoder.live_outputs(stream_runs(decoder.stream(fitted, NAMES, task), runs, chunks), task.classes)
        assert compare({1: (live, offline)})["different"] == []


def test_stream_discovery_retries_then_gives_up(monkeypatch):
    from neuromirror import benchmark, receiver
    calls = []

    def flaky(name, timeout):
        calls.append(name)
        if len(calls) < 3:
            raise TimeoutError(f"no stream named {name} found")
        return "inlet"

    monkeypatch.setattr(receiver, "_open", flaky)
    assert benchmark._discover("x") == "inlet" and len(calls) == 3
    calls.clear()
    monkeypatch.setattr(receiver, "_open", lambda name, timeout: calls.append(name) or (_ for _ in ()).throw(TimeoutError(name)))
    with pytest.raises(TimeoutError):
        benchmark._discover("y")
    assert len(calls) == benchmark.ATTEMPTS
