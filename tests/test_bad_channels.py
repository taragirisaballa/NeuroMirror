import mne
import numpy as np
import pytest
from mne.channels.interpolation import _make_interpolation_matrix

from neuromirror import open_recording
from neuromirror.asr import ASR
from neuromirror.bad_channels import BadChannelRepair, SphericalSpline, calibrate, unit_sphere
from neuromirror.features import band_features, running_standardize
from neuromirror.motor_imagery import load_trials
from neuromirror.online import LiveDecoder
from neuromirror.scenarios import BadChannels, LineNoise, electrode_positions

NAMES = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "Fc5", "Fc1", "Fc2", "Fc6", "T7", "C5",
         "C3", "C1", "Cz", "C2", "C4", "C6", "T8", "Cp5", "Cp3", "Cp1", "Cp2", "Cp4", "Cp6",
         "P7", "P3", "Pz", "P4", "P8", "Oz"]
RATE = 160.0


def scalp(seconds=40, seed=0, names=NAMES):
    rng = np.random.default_rng(seed)
    positions = electrode_positions(names)
    center = positions.mean(axis=0)
    sources = center + 0.09 * rng.normal(size=(6, 3))
    weights = np.exp(-((positions[:, None] - sources[None]) ** 2).sum(-1) / (2 * 0.06**2))
    n = round(seconds * RATE)
    activity = np.cumsum(rng.normal(size=(6, n)), axis=1)
    activity = activity - np.array([np.convolve(a, np.ones(64) / 64, "same") for a in activity])
    signal = weights @ activity
    return 1e-5 * (signal + 0.02 * signal.std() * rng.normal(size=signal.shape))


def weak_t7_recordings(count=5, seconds=40):
    data = scalp(seconds=count * seconds)
    t7 = NAMES.index("T7")
    data[t7] += 1.6 * data[t7].std() * np.random.default_rng(5).normal(size=data.shape[1])
    n = round(seconds * RATE)
    return [data[:, i * n : (i + 1) * n] for i in range(count)]


def learned_normal(recordings):
    return calibrate([BadChannelRepair(RATE, NAMES).survey(r) for r in recordings])


def test_calibration_learns_each_channels_own_normal():
    surveys = [BadChannelRepair(RATE, NAMES).survey(r) for r in weak_t7_recordings()[:4]]
    normal = calibrate(surveys)
    assert set(normal) == set(NAMES)
    assert normal["T7"] == np.percentile(np.concatenate([s["T7"] for s in surveys]), 5)
    assert np.tanh(normal["T7"]) < 0.5 < 0.9 < np.tanh(normal["C3"])


def test_channel_with_lower_but_normal_correlation_is_not_flagged():
    *training, recording = weak_t7_recordings()
    old = BadChannelRepair(RATE, NAMES)
    old.apply(recording)
    assert "T7" in {c["channel"] for c in old.changes if c["bad"]}
    repair = BadChannelRepair(RATE, NAMES, normal=learned_normal(training))
    np.testing.assert_array_equal(repair.apply(recording), recording)
    assert repair.changes == []


@pytest.mark.parametrize("channel", ["T7", "C3"])
def test_calibrated_repair_still_catches_a_dead_channel(channel):
    *training, recording = weak_t7_recordings()
    recording = recording.copy()
    recording[NAMES.index(channel), round(20 * RATE) :] = 0.0
    repair = BadChannelRepair(RATE, NAMES, normal=learned_normal(training))
    repair.apply(recording)
    assert [(c["channel"], c["bad"]) for c in repair.changes] == [(channel, True)]
    assert 20.0 < repair.changes[0]["time"] < 25.0


def test_spline_matches_mne():
    unit = unit_sphere(electrode_positions(NAMES))
    spline = SphericalSpline(electrode_positions(NAMES))
    bad = [0, 13]
    good = np.setdiff1d(np.arange(32), bad)
    np.testing.assert_allclose(spline.interpolate(good, bad),
                               _make_interpolation_matrix(unit[good], unit[bad]), atol=1e-9)


def test_leave_one_out_shortcut_matches_refitting():
    spline = SphericalSpline(electrode_positions(NAMES))
    good = np.setdiff1d(np.arange(32), [5])
    fast = spline.leave_one_out(good)
    for k, channel in enumerate(good):
        rest = np.delete(np.arange(len(good)), k)
        slow = spline.interpolate(good[rest], [channel])[0]
        np.testing.assert_allclose(fast[k, rest], slow, atol=1e-9)
        assert fast[k, k] == 0


def test_interpolation_recovers_a_smooth_field():
    data = scalp(seconds=5)
    spline = SphericalSpline(electrode_positions(NAMES))
    c3 = NAMES.index("C3")
    good = np.setdiff1d(np.arange(32), [c3])
    estimate = spline.interpolate(good, [c3]) @ data[good]
    assert np.corrcoef(estimate[0], data[c3])[0, 1] > 0.95


def test_clean_data_passes_through_untouched():
    data = scalp()
    repair = BadChannelRepair(RATE, NAMES)
    out = repair.apply(data)
    assert repair.changes == []
    np.testing.assert_array_equal(out, data)


@pytest.mark.parametrize("mode", ["flat", "noisy"])
def test_failing_channel_is_caught_and_repaired(mode):
    clean = scalp()
    broken = BadChannels(RATE, NAMES, clean.shape[1], names=["C3"], mode=mode, onset=20.0,
                         amplitude=10 * clean.std()).transform(clean, 0)
    repair = BadChannelRepair(RATE, NAMES)
    out = repair.apply(broken)
    assert [(c["channel"], c["bad"]) for c in repair.changes] == [("C3", True)]
    caught = repair.changes[0]["time"]
    assert 20.0 < caught < 25.0
    c3, settled = NAMES.index("C3"), round((caught + 0.5) * RATE)
    np.testing.assert_array_equal(out[:, : round(20 * RATE)], clean[:, : round(20 * RATE)])
    assert np.corrcoef(out[c3, settled:], clean[c3, settled:])[0, 1] > 0.95


def test_channel_is_released_after_it_recovers():
    clean = scalp(seconds=60)
    data = clean.copy()
    span = slice(round(15 * RATE), round(30 * RATE))
    data[13, span] += 10 * clean.std() * np.random.default_rng(1).normal(size=span.stop - span.start)
    repair = BadChannelRepair(RATE, NAMES)
    repair.apply(data)
    assert [(c["channel"], c["bad"]) for c in repair.changes] == [("C3", True), ("C3", False)]
    assert 30.0 < repair.changes[1]["time"] < 40.0
    assert not repair.bad.any()


def test_full_cap_still_releases_and_queues_channels():
    data = scalp(seconds=60)
    c3, pz, fz = NAMES.index("C3"), NAMES.index("Pz"), NAMES.index("Fz")
    data[c3, round(10 * RATE) : round(30 * RATE)] = 0.0
    data[pz, round(10 * RATE) :] = 0.0
    data[fz, round(20 * RATE) :] = 0.0
    repair = BadChannelRepair(RATE, NAMES, max_bad=2 / 32)
    repair.apply(data)
    events = [(c["channel"], c["bad"]) for c in repair.changes]
    assert sorted(events[:2]) == [("C3", True), ("Pz", True)]
    assert sorted(events[2:]) == [("C3", False), ("Fz", True)]
    assert repair.changes[2]["time"] == repair.changes[3]["time"] > 30.0
    assert repair.bad_names == ["Fz", "Pz"]


@pytest.mark.parametrize("calibrated", [False, True])
@pytest.mark.parametrize("size", [1, 7, 40, 1000])
def test_output_does_not_depend_on_chunk_size(size, calibrated):
    data = BadChannels(RATE, NAMES, round(40 * RATE), names=["C3", "Pz"], mode="flat",
                       onset=12.0).transform(scalp(), 0)
    normal = learned_normal(weak_t7_recordings()[:4]) if calibrated else None
    whole = BadChannelRepair(RATE, NAMES, normal=normal).apply(data)
    repair = BadChannelRepair(RATE, NAMES, normal=normal)
    pieces = [repair.process(data[:, i : i + size]) for i in range(0, data.shape[1], size)]
    np.testing.assert_array_equal(np.concatenate(pieces, axis=1), whole)
    assert len(repair.changes) == 2


def with_line_noise(data, seed=1):
    noise = LineNoise(RATE, NAMES, data.shape[1], 60.0, 3 * data.std(), seed=seed)
    return noise.transform(data, 0)


def test_line_noise_is_not_mistaken_for_bad_channels():
    noisy = with_line_noise(scalp())
    blind = BadChannelRepair(RATE, NAMES)
    blind.apply(noisy)
    assert any(c["bad"] for c in blind.changes)
    repair = BadChannelRepair(RATE, NAMES, line_frequency=60.0)
    np.testing.assert_array_equal(repair.apply(noisy), noisy)
    assert repair.changes == []


def test_dead_channel_is_still_caught_through_line_noise():
    data = scalp()
    data[NAMES.index("C3"), round(20 * RATE) :] = 0.0
    repair = BadChannelRepair(RATE, NAMES, line_frequency=60.0)
    repair.apply(with_line_noise(data))
    assert [(c["channel"], c["bad"]) for c in repair.changes] == [("C3", True)]
    assert 20.0 < repair.changes[0]["time"] < 25.0


@pytest.mark.parametrize("size", [1, 7, 1000])
def test_notch_does_not_depend_on_chunk_size(size):
    data = with_line_noise(BadChannels(RATE, NAMES, round(40 * RATE), names=["C3"], mode="flat",
                                       onset=12.0).transform(scalp(), 0))
    whole = BadChannelRepair(RATE, NAMES, line_frequency=60.0).apply(data)
    repair = BadChannelRepair(RATE, NAMES, line_frequency=60.0)
    pieces = [repair.process(data[:, i : i + size]) for i in range(0, data.shape[1], size)]
    np.testing.assert_array_equal(np.concatenate(pieces, axis=1), whole)
    assert [(c["channel"], c["bad"]) for c in repair.changes] == [("C3", True)]


def test_line_frequency_above_nyquist_is_ignored():
    assert BadChannelRepair(100.0, NAMES, line_frequency=60.0).notch is None


def test_future_samples_never_change_past_output():
    data = scalp()
    later = data.copy()
    cut = round(18 * RATE) + 3
    later[13, cut:] = 0.0
    first, second = BadChannelRepair(RATE, NAMES).apply(data), BadChannelRepair(RATE, NAMES).apply(later)
    np.testing.assert_array_equal(first[:, :cut], second[:, :cut])
    assert not np.array_equal(first[:, cut:], second[:, cut:])


class Spy:
    def __init__(self):
        self.rows = []

    def predict(self, X):
        self.rows.append(X[0].copy())
        return [len(self.rows) % 2]


@pytest.mark.parametrize("calibrated", [False, True])
def test_live_decoder_with_repair_matches_offline_exactly(tmp_path, calibrated):
    info = mne.create_info(NAMES, RATE, "eeg")
    raw = mne.io.RawArray(scalp(seed=4), info, verbose="error")
    raw.set_annotations(mne.Annotations([1, 6, 11, 16, 21, 26, 31], [4] * 7,
                                        ["T1", "T2", "T1", "T2", "T1", "T2", "T1"]))
    path = tmp_path / "run_eeg.fif"
    raw.save(path, verbose="error")

    def corrupt(recording):
        return [BadChannels.from_recording(recording, names=["C3"], mode="flat", onset=14.0)]

    normal = learned_normal(weak_t7_recordings()[:4]) if calibrated else None
    offline = BadChannelRepair(RATE, NAMES, normal=normal)
    trials, labels, channels, rate = load_trials([path], method="causal", scenarios=corrupt,
                                                 cleaner=offline.apply)
    assert [(c["channel"], c["bad"]) for c in offline.changes] == [("C3", True)]
    picks = ["C3", "Cz", "C4"]
    rows = [channels.index(p) for p in picks]
    features = band_features(trials[:, rows], rate, picks)[0]
    prior = (features.mean(0), features.std(0))
    spy, live = Spy(), BadChannelRepair(RATE, NAMES, normal=normal)
    decoder = LiveDecoder(spy, *prior, channels, picks, lambda t: band_features(t, rate, picks)[0],
                          rate, warmup=2, cleaner=live)
    recording = open_recording(path)
    data = corrupt(recording)[0].transform(recording.read(0, recording.n_samples), 0)
    stamps = 50 + np.arange(recording.n_samples) / rate
    cues = [(e.label, 50 + e.onset) for e in recording.events]
    decoder.start_run()
    for i in range(0, recording.n_samples, 7):
        due = [c for c in cues if c[1] <= stamps[i : i + 7][-1]]
        cues = [c for c in cues if c not in due]
        decoder.push_events([c[0] for c in due], [c[1] for c in due])
        decoder.push_data(data[:, i : i + 7], stamps[i : i + 7], 0.0)
    assert live.changes == offline.changes
    assert len(spy.rows) == len(labels) == 7
    np.testing.assert_array_equal(np.array(spy.rows), running_standardize(features, *prior, warmup=2))


def test_live_decoder_refuses_a_cleaner_with_lookahead():
    asr = ASR(RATE, lookahead=0.1)
    with pytest.raises(ValueError):
        LiveDecoder(Spy(), np.zeros(3), np.ones(3), NAMES, ["C3"], None, RATE, cleaner=asr)
