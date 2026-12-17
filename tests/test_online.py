import mne
import numpy as np
import pytest

from neuromirror import open_recording

from neuromirror.features import band_features
from neuromirror.motor_imagery import bandpass, load_trials
from neuromirror.features import running_standardize
from neuromirror.online import (LiveDecoder, LiveRiemannDecoder, RingBuffer, RunningStats,
                                StreamingBandpass)
from neuromirror.riemann import RunningMean, covariances, tangent_vectors
from neuromirror.self_paced import CusumTrigger, run_trigger, window_ends


@pytest.mark.parametrize("size", [1, 7, 10, 33])
def test_streaming_filter_matches_whole_run_exactly(size):
    data = np.random.default_rng(0).normal(0, 1e-5, (4, 1000))
    whole = bandpass(data, 160.0, (1.0, 40.0), "causal")
    stream = StreamingBandpass(160.0, (1.0, 40.0), 4)
    chunked = np.concatenate(
        [stream.process(data[:, i : i + size]) for i in range(0, 1000, size)], axis=1
    )
    np.testing.assert_array_equal(chunked, whole)


def test_features_do_not_depend_on_batch():
    trials = np.random.default_rng(0).normal(size=(30, 5, 480))
    names = [str(i) for i in range(5)]
    batch = band_features(trials, 160.0, names)[0]
    alone = np.vstack([band_features(t[None], 160.0, names)[0] for t in trials])
    np.testing.assert_array_equal(batch, alone)


def test_running_stats_match_numpy():
    rows = np.random.default_rng(1).normal(3, 2, (50, 4))
    stats = RunningStats(4)
    for i, row in enumerate(rows, 1):
        stats.update(row)
        np.testing.assert_allclose(stats.mean, rows[:i].mean(0), rtol=1e-12)
        np.testing.assert_allclose(stats.std, rows[:i].std(0), rtol=1e-12, atol=1e-12)


def test_running_stats_stay_accurate_with_a_large_offset():
    rows = 1e9 + np.random.default_rng(2).normal(0, 1, (1000, 1))
    stats = RunningStats(1)
    for row in rows:
        stats.update(row)
    np.testing.assert_allclose(stats.std, rows.std(0), rtol=1e-6)


def test_ring_buffer_wraps_and_refuses_overwritten_samples():
    ring = RingBuffer(2, 25)
    data = np.arange(120.0).reshape(2, 60)
    for i in range(0, 60, 7):
        ring.write(data[:, i : i + 7], np.arange(i, min(i + 7, 60)) / 10)
    values, stamps = ring.read(40, 60)
    np.testing.assert_array_equal(values, data[:, 40:60])
    np.testing.assert_array_equal(stamps, np.arange(40, 60) / 10)
    assert ring.find(5.0) == 50 and ring.find(1.0) is None
    quarters = RingBuffer(1, 10)
    quarters.write(np.zeros((1, 8)), np.arange(8) / 4)
    assert quarters.find(1.1, 0.125) == 4 and quarters.find(1.125, 0.125) == 5
    assert quarters.find(1.2, 0.125) == 5 and quarters.find(1.2, 0.01) is None
    with pytest.raises(IndexError):
        ring.read(30, 40)
    with pytest.raises(IndexError):
        ring.read(50, 61)
    with pytest.raises(ValueError):
        ring.write(np.zeros((2, 26)), np.zeros(26))


class Spy:
    def __init__(self):
        self.rows = []

    def predict(self, X):
        self.rows.append(X[0].copy())
        return [len(self.rows) % 2]


def test_live_decoder_matches_offline_pipeline_exactly(tmp_path):
    names = ["C3", "Cz", "C4", "Pz"]
    rng = np.random.default_rng(3)
    info = mne.create_info(names, 160.0, "eeg")
    raw = mne.io.RawArray(rng.normal(0, 1e-5, (4, 160 * 40)), info, verbose="error")
    raw.set_annotations(mne.Annotations([1, 5, 9, 13, 17, 21, 37.5], [4] * 7,
                                        ["T1", "T2", "T0", "T2", "T1", "T2", "T1"]))
    path = tmp_path / "run_eeg.fif"
    raw.save(path, verbose="error")
    trials, labels, channels, rate = load_trials([path], method="causal")
    picks = ["C3", "Cz", "C4"]
    features = band_features(trials[:, :3], rate, picks)[0]
    prior = (features.mean(0) + 1, features.std(0) * 2)
    spy = Spy()
    decoder = LiveDecoder(spy, *prior, channels, picks,
                          lambda t: band_features(t, rate, picks)[0], rate, warmup=2)
    recording = open_recording(path)
    data, stamps = recording.read(0, recording.n_samples), 50 + np.arange(recording.n_samples) / rate
    decoder.start_run()
    cues = [(e.label, 50 + e.onset) for e in recording.events]
    for i in range(0, recording.n_samples, 7):
        due = [c for c in cues if c[1] <= stamps[i : i + 7][-1]]
        cues = [c for c in cues if c not in due]
        decoder.push_events([c[0] for c in due], [c[1] for c in due])
        decoder.push_data(data[:, i : i + 7], stamps[i : i + 7], 0.0)
    assert [d["label"] for d in decoder.decisions] == [("T1", "T2")[l] for l in labels]
    assert len(labels) == 5
    np.testing.assert_array_equal(np.array(spy.rows), running_standardize(features, *prior, warmup=2))


@pytest.mark.parametrize("size", [1, 7, 50])
def test_riemannian_decoder_matches_offline_exactly_across_runs(size):
    rate, names, picks = 160.0, ["C3", "Cz", "C4", "Pz", "Fz"], ["C3", "Cz", "C4"]
    rng = np.random.default_rng(4)
    runs = [rng.normal(0, 1e-5, (5, 160 * 30)) for _ in range(2)]
    cues = [[2.0, 9.25, 17.0], [1.0, 12.5, 25.0]]
    spy = Spy()
    decoder = LiveRiemannDecoder(spy, names, picks, rate)
    running, expected = RunningMean(3), []
    for data, onsets in zip(runs, cues):
        filtered = bandpass(data, rate, (8.0, 30.0), "causal")
        filtered = (filtered - filtered.mean(axis=0))[:3]
        ends = window_ends(data.shape[1], 160, 40)
        refs = []
        for end in ends:
            running.update(covariances(filtered[None, :, end - 160 : end])[0])
            refs.append(running.value)
        for onset in onsets:
            start = round((onset + 0.5) * rate)
            stop = start + 480
            ref = refs[np.searchsorted(ends, stop, side="right") - 1]
            expected.append(tangent_vectors(covariances(filtered[None, :, start:stop]), ref)[0])

        stamps = 100 + np.arange(data.shape[1]) / rate
        decoder.start_run()
        decoder.push_events(["T1"] * len(onsets), [100 + o for o in onsets])
        for i in range(0, data.shape[1], size):
            decoder.push_data(data[:, i : i + size], stamps[i : i + size], 0.0)
    assert len(decoder.decisions) == 6
    np.testing.assert_array_equal(np.array(spy.rows), np.array(expected))


class FlagAt:
    delay = 0

    def __init__(self, sample):
        self.sample = sample

    def reset(self):
        self.changes, self.position = [], 0

    def process(self, chunk):
        if self.position < self.sample <= self.position + chunk.shape[1]:
            self.changes.append({"sample": self.sample})
        self.position += chunk.shape[1]
        return chunk


@pytest.mark.parametrize("restart", [None, 2.0])
def test_riemannian_decoder_restarts_its_reference_when_the_repair_changes(restart):
    names = ["C3", "Cz", "C4", "Pz"]
    data = np.random.default_rng(6).normal(0, 1e-5, (4, 160 * 30))
    decoder = LiveRiemannDecoder(Spy(), names, ["C3", "Cz", "C4"], 160.0, restart=restart,
                                 cleaner=FlagAt(160 * 20))
    decoder.start_run()
    counts = []
    for i in range(0, data.shape[1], 10):
        decoder.push_data(data[:, i : i + 10], 100 + np.arange(i, i + 10) / 160.0, 0.0)
        counts.append(decoder.running.count)
    windows = (data.shape[1] - 160) // 40 + 1
    if restart is None:
        assert counts[-1] == windows
    else:
        after = (data.shape[1] - 160 * 20) // 40 + 1
        assert counts[-1] == 8 + after


class Softmax:
    def __init__(self, size):
        self.weights = np.random.default_rng(7).normal(0, 3, (size, 3))
        self.rows = []

    def predict_proba(self, X):
        self.rows.append(X[0].copy())
        scores = np.exp(X @ self.weights)
        return scores / scores.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("size", [1, 10, 50])
def test_self_paced_windows_and_commands_match_offline_exactly(size):
    rate, names, picks = 160.0, ["C3", "Cz", "C4", "Pz", "Fz"], ["C3", "Cz", "C4"]
    rng = np.random.default_rng(8)
    runs = [rng.normal(0, 1e-5, (5, 160 * 40)) for _ in range(2)]
    model = Softmax(6)
    decoder = LiveRiemannDecoder(Spy(), names, picks, rate, window_model=model,
                                 trigger=CusumTrigger(2.0, refractory=4))
    running, vectors, commands = RunningMean(3), [], []
    for r, data in enumerate(runs):
        filtered = bandpass(data, rate, (8.0, 30.0), "causal")
        filtered = (filtered - filtered.mean(axis=0))[:3]
        ends = window_ends(data.shape[1], 160, 40)
        mine = []
        for end in ends:
            covariance = covariances(filtered[None, :, end - 160 : end])
            running.update(covariance[0])
            mine.append(tangent_vectors(covariance, running.value)[0])
        vectors += mine
        proba = np.exp(np.array(mine) @ model.weights)
        proba /= proba.sum(axis=1, keepdims=True)
        commands += [(r, round(t * rate), c) for t, c in
                     run_trigger(CusumTrigger(2.0, refractory=4), proba, ends / rate)]
        decoder.start_run()
        stamps = 100 + np.arange(data.shape[1]) / rate
        for i in range(0, data.shape[1], size):
            decoder.push_data(data[:, i : i + size], stamps[i : i + size], 0.0)
    np.testing.assert_array_equal(np.array(model.rows), np.array(vectors))
    assert len(commands) > 3
    assert [(c["run"], c["sample"], c["command"]) for c in decoder.commands] == commands
