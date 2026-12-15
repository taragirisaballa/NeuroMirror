import mne
import numpy as np
import pytest

from neuromirror.decoding import (
    across_subjects,
    across_subjects_predictions,
    csp_lda,
    gradient_boosting,
    subject_scores,
    summarize,
    within_subjects,
)
from neuromirror.features import BANDS, band_features, running_standardize, standardize
from neuromirror.motor_imagery import load_trials


def make_run(folder, name, rate=160.0, seconds=30):
    n = int(rate * seconds)
    info = mne.create_info(["C3", "C4", "Cz"], rate, "eeg")
    data = np.random.default_rng(0).normal(0, 1e-5, (3, n))
    raw = mne.io.RawArray(data, info, verbose="error")
    raw.set_annotations(
        mne.Annotations([0, 4, 8, 12, 29], [4] * 5, ["T0", "T1", "T2", "T1", "T2"])
    )
    path = folder / f"{name}_eeg.fif"
    raw.save(path, verbose="error")
    return path


def test_trials_are_cut_from_left_and_right_cues(tmp_path):
    trials, labels, channels, rate = load_trials([make_run(tmp_path, "a")])
    assert trials.shape == (3, 3, 480)
    assert labels.tolist() == [0, 1, 0]
    assert channels == ["C3", "C4", "Cz"]
    np.testing.assert_allclose(trials.mean(axis=1), 0, atol=1e-12)


def test_mixed_sampling_rates_are_rejected(tmp_path):
    paths = [make_run(tmp_path, "a"), make_run(tmp_path, "b", rate=128.0)]
    with pytest.raises(ValueError, match="128"):
        load_trials(paths)


def test_band_features_find_the_right_rhythm():
    rate = 160
    t = np.arange(rate * 3) / rate
    trials = np.stack([np.sin(2 * np.pi * 10 * t), np.sin(2 * np.pi * 25 * t)])[None]
    features, names = band_features(trials, rate, ["A", "B"])
    assert len(names) == features.shape[1] == 2 * len(BANDS) * 2
    values = dict(zip(names, features[0]))
    assert max(BANDS, key=lambda b: values[f"A/{b}/log_power"]) == "mu"
    assert max(BANDS, key=lambda b: values[f"B/{b}/log_power"]) == "high_beta"
    assert values["A/mu/relative_power"] > 0.9


def test_standardize_handles_constant_columns():
    features = np.array([[1.0, 5.0], [3.0, 5.0]])
    result = standardize(features)
    np.testing.assert_allclose(result, [[-1, 0], [1, 0]])


def separable_features(subjects=6, trials=40, seed=0):
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], subjects * trials // 2)
    X = rng.normal(size=(y.size, 30))
    X[:, 3] += 3 * y
    return X, y, np.repeat(np.arange(subjects), trials)


def test_gradient_boosting_learns_across_and_within_subjects():
    X, y, subjects = separable_features()
    across = summarize(across_subjects(gradient_boosting(), X, y, subjects, folds=3))
    within = summarize(within_subjects(gradient_boosting(), X, y, subjects))
    assert across["subjects"] == 6
    assert across["mean"] > 0.9
    assert within["mean"] > 0.85
    assert across["ci95"][0] <= across["mean"] <= across["ci95"][1]


def test_csp_finds_variance_differences():
    rng = np.random.default_rng(1)
    y = np.tile([0, 1], 40)
    X = rng.normal(size=(80, 4, 200))
    X[y == 0, 0] *= 4
    X[y == 1, 1] *= 4
    subjects = np.repeat([0, 1], 40)
    assert summarize(within_subjects(csp_lda(2), X, y, subjects))["mean"] > 0.9


def test_summary_of_identical_scores_has_no_spread():
    assert summarize({1: 0.8, 2: 0.8})["ci95"] == (0.8, 0.8)


def test_causal_filter_never_uses_future_samples():
    from neuromirror.motor_imagery import bandpass

    rng = np.random.default_rng(2)
    signal = rng.normal(size=(2, 1600))
    changed = signal.copy()
    changed[:, 800:] = rng.normal(size=(2, 800))
    for method, uses_future in (("causal", False), ("zero_phase", True), ("fir", True)):
        before = bandpass(signal, 160.0, (1.0, 40.0), method)[:, :800]
        after = bandpass(changed, 160.0, (1.0, 40.0), method)[:, :800]
        assert (not np.array_equal(before, after)) == uses_future, method


def test_zero_phase_and_causal_share_the_same_filter():
    from neuromirror.motor_imagery import bandpass

    t = np.arange(1600) / 160.0
    tone = np.sin(2 * np.pi * 10 * t)[None]
    causal = bandpass(tone, 160.0, (8.0, 13.0), "causal")[:, 800:]
    zero_phase = bandpass(tone, 160.0, (8.0, 13.0), "zero_phase")[:, 800:]
    assert np.abs(zero_phase).max() > 0.9
    assert np.abs(causal).max() > 0.9


def test_unknown_filter_is_rejected():
    from neuromirror.motor_imagery import bandpass

    with pytest.raises(ValueError, match="unknown filter"):
        bandpass(np.zeros((1, 100)), 160.0, (1.0, 40.0), "magic")


def test_band_features_work_on_short_windows():
    rate = 160
    t = np.arange(rate // 2) / rate
    trials = np.sin(2 * np.pi * 10 * t)[None, None]
    features, names = band_features(trials, rate, ["A"])
    values = dict(zip(names, features[0]))
    assert np.all(np.isfinite(features))
    assert max(BANDS, key=lambda b: values[f"A/{b}/log_power"]) == "mu"


def test_position_scores_show_when_information_appears():
    from neuromirror.decoding import across_subjects_by_position

    X, y, subjects = separable_features()
    noise = np.random.default_rng(3).normal(size=X.shape)
    scores = across_subjects_by_position(
        gradient_boosting(), [noise, X], y, subjects, folds=3
    )
    noise_score = summarize(scores[0])["mean"]
    signal_score = summarize(scores[1])["mean"]
    assert noise_score < 0.65
    assert signal_score > 0.75
    assert signal_score - noise_score > 0.2


def test_crop_takes_the_right_samples():
    from neuromirror.motor_imagery import crop

    trials = np.arange(640)[None, None]
    window = crop(trials, 160.0, start=1.5, length=1.0, trial_start=0.5)
    assert window[0, 0, 0] == 160 and window.shape[-1] == 160
    with pytest.raises(ValueError, match="before"):
        crop(trials, 160.0, start=0.0, length=1.0, trial_start=0.5)
    with pytest.raises(ValueError, match="past the end"):
        crop(trials, 160.0, start=3.6, length=1.0, trial_start=0.5)


def test_running_standardize_never_looks_ahead():
    features = np.random.default_rng(0).normal(5, 2, (20, 3))
    scaled = running_standardize(features, np.zeros(3), np.ones(3), warmup=5)
    changed = features.copy()
    changed[10:] += 100
    np.testing.assert_array_equal(running_standardize(changed, np.zeros(3), np.ones(3), 5)[:10], scaled[:10])
    np.testing.assert_array_equal(scaled[:5], features[:5])
    past = features[:7]
    np.testing.assert_allclose(scaled[7], (features[7] - past.mean(0)) / past.std(0))


def test_predictions_prepare_sees_only_training_rows():
    rng = np.random.default_rng(0)
    subjects = np.repeat(np.arange(10), 20)
    y = np.tile([0, 1], 100)
    X = rng.normal(size=(200, 2)) + 3 * y[:, None]
    seen = []

    def prepare(data, train):
        seen.append(set(subjects[train]))
        return data

    predictions = across_subjects_predictions(gradient_boosting(k=2), X, y, subjects, prepare, folds=5)
    assert len(seen) == 5 and all(len(s) == 8 for s in seen)
    scores = subject_scores(predictions, y, subjects)
    assert len(scores) == 10 and np.mean(list(scores.values())) > 0.7
    early = subject_scores(predictions, y, subjects, np.tile(np.arange(20) < 5, 10))
    assert set(early) == set(range(10))
