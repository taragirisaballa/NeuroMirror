import mne
import numpy as np
import pytest

from neuromirror import open_recording
from neuromirror.features import band_features, running_standardize
from neuromirror.motor_imagery import bandpass
from neuromirror.network import NetworkFaults, linear_fill
from neuromirror.online import LiveDecoder

RATE = 160.0


@pytest.mark.parametrize("loss, burst", [(0.01, 0.05), (0.05, 0.05), (0.01, 0.5)])
def test_loss_rate_and_burst_length_match_their_targets(loss, burst):
    runs = [NetworkFaults(RATE, 2_000_000, loss=loss, burst=burst, seed=s) for s in range(4)]
    assert np.mean([r.lost.mean() for r in runs]) == pytest.approx(loss, rel=0.08)
    lengths = [e["duration"] for r in runs for e in r.events]
    assert np.mean(lengths) == pytest.approx(burst, rel=0.08)


def test_faults_are_reproducible_and_logged():
    a = NetworkFaults(RATE, 20000, loss=0.03, stalls_per_minute=4, seed=2)
    b = NetworkFaults(RATE, 20000, loss=0.03, stalls_per_minute=4, seed=2)
    np.testing.assert_array_equal(a.lost, b.lost)
    assert a.events == b.events
    lost = sum(e["last"] - e["first"] for e in a.events if e["kind"] == "loss")
    assert lost == a.lost.sum()
    np.testing.assert_array_equal(a.keep(100, 900), ~a.lost[100:900])
    assert not np.array_equal(a.lost, NetworkFaults(RATE, 20000, loss=0.03, seed=3).lost)


def test_stalls_hold_samples_until_they_end():
    faults = NetworkFaults(RATE, 20000, stalls_per_minute=6, seed=1)
    onset, length = faults.stalls[0]
    inside = round((onset + length / 2) * RATE)
    assert faults.release(inside) == onset + length
    before = round(onset * RATE) - 1
    assert faults.release(before) == before / RATE


def test_linear_fill_bridges_gaps():
    data = np.array([[0.0, 9.0, 9.0, 3.0, 4.0, 9.0, 8.0]])
    missing = np.array([False, True, True, False, False, True, False])
    np.testing.assert_allclose(linear_fill(data, missing), [[0, 1, 2, 3, 4, 6, 8]])


class Spy:
    def __init__(self):
        self.rows = []

    def predict(self, X):
        self.rows.append(X[0].copy())
        return [len(self.rows) % 2]


def lossy_run(tmp_path):
    names = ["C3", "Cz", "C4", "Pz"]
    rng = np.random.default_rng(3)
    raw = mne.io.RawArray(rng.normal(0, 1e-5, (4, round(RATE * 60))), mne.create_info(names, RATE, "eeg"),
                          verbose="error")
    onsets = [2, 7, 12, 17, 22, 27, 32, 37, 42, 47, 52]
    raw.set_annotations(mne.Annotations(onsets, [4] * len(onsets), ["T1", "T2"] * 5 + ["T1"]))
    path = tmp_path / "run_eeg.fif"
    raw.save(path, verbose="error")
    recording = open_recording(path)
    faults = NetworkFaults.from_recording(recording, loss=0.08, burst=0.3, seed=8)
    assert faults.lost[0] and faults.events
    return recording, faults, names


def stream(recording, faults, decoder, size=7, speed=1.0):
    data = recording.read(0, recording.n_samples)
    stamps = 50 + np.arange(recording.n_samples) / (RATE * speed)
    cues = [(e.label, 50 + e.onset / speed) for e in recording.events]
    decoder.start_run()
    for i in range(0, recording.n_samples, size):
        due = [c for c in cues if c[1] <= stamps[min(i + size, recording.n_samples) - 1]]
        cues = [c for c in cues if c not in due]
        decoder.push_events([c[0] for c in due], [c[1] for c in due])
        keep = faults.keep(i, i + size)
        if keep.any():
            decoder.push_data(data[:, i : i + size][:, keep], stamps[i : i + size][keep], 0.0)


def offline(recording, faults, names, picks, max_missing):
    data, first = faults.received(recording.read(0, recording.n_samples))
    clean = bandpass(data, RATE, (1.0, 40.0), "causal")
    clean = clean - clean.mean(axis=0)
    lost = faults.lost[first : first + data.shape[1]]
    rows, missing = [], []
    for event in recording.events:
        start = round(event.onset * RATE) - first + round(0.5 * RATE)
        if start - round(0.5 * RATE) < 0:
            continue
        rows.append(clean[[names.index(p) for p in picks], start : start + round(3 * RATE)])
        missing.append(lost[start : start + round(3 * RATE)].mean())
    keep = np.array(missing) <= max_missing
    return band_features(np.array(rows)[keep], RATE, picks)[0], np.array(missing)


@pytest.mark.parametrize("speed", [1.0, 10.0])
def test_live_decoder_with_lost_samples_matches_offline_fill_exactly(tmp_path, speed):
    recording, faults, names = lossy_run(tmp_path)
    picks = ["C3", "Cz", "C4"]
    features, missing = offline(recording, faults, names, picks, max_missing=0.05)
    prior = (features.mean(0) + 1, features.std(0) * 2)
    spy = Spy()
    decoder = LiveDecoder(spy, *prior, names, picks, lambda t: band_features(t, RATE, picks)[0], RATE,
                          warmup=2, speed=speed, max_missing=0.05)
    stream(recording, faults, decoder, speed=speed)
    received = np.flatnonzero(~faults.lost)
    assert sum(g["length"] for g in decoder.gaps) == faults.lost[received[0] : received[-1]].sum() > 0
    made = [d for d in decoder.decisions if d.get("reason") != "no data"]
    np.testing.assert_allclose([d["missing"] for d in made], missing)
    assert sum(d["prediction"] is None for d in made) == (missing > 0.05).sum() > 0
    np.testing.assert_array_equal(np.array(spy.rows), running_standardize(features, *prior, warmup=2))


def test_ignoring_gaps_shifts_every_later_trial(tmp_path):
    recording, faults, names = lossy_run(tmp_path)
    picks = ["C3", "Cz", "C4"]
    features, _ = offline(recording, faults, names, picks, max_missing=1.0)
    prior = (features.mean(0), features.std(0))
    filled, ignored = Spy(), Spy()
    for spy, fill in ((filled, True), (ignored, False)):
        decoder = LiveDecoder(spy, *prior, names, picks, lambda t: band_features(t, RATE, picks)[0], RATE,
                              warmup=2, fill_gaps=fill)
        stream(recording, faults, decoder)
    np.testing.assert_array_equal(np.array(filled.rows), running_standardize(features, *prior, warmup=2))
    assert len(ignored.rows) < len(filled.rows) or not np.allclose(ignored.rows, filled.rows[: len(ignored.rows)])


def test_out_of_order_samples_are_refused():
    decoder = LiveDecoder(Spy(), np.zeros(3), np.ones(3), ["C3", "Cz", "C4"], ["C3"], None, RATE)
    decoder.start_run()
    decoder.push_data(np.zeros((3, 4)), 10 + np.arange(4) / RATE, 0.0)
    with pytest.raises(ValueError):
        decoder.push_data(np.zeros((3, 3)), 10 + np.array([6, 5, 9]) / RATE, 0.0)
