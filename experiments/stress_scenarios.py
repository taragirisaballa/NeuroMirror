import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from neuromirror import open_recording
from neuromirror.asr import ASR
from neuromirror.decoding import csp_lda, gradient_boosting, summarize
from neuromirror.features import band_features, running_standardize
from neuromirror.motor_imagery import DEFAULT_ROOT, bandpass, load_trials, subject_files
from neuromirror.scenarios import BadChannels, Blinks, Drift, LineNoise, Muscle

RATE = 160.0
SENSORIMOTOR = [p + s for p in ("Fc", "C", "Cp") for s in ("5", "3", "1", "z", "2", "4", "6")]
BANDS = {"wide": (1.0, 40.0), "narrow": (8.0, 30.0)}
METHODS = {
    "no ASR": None,
    "ASR k=20 causal": {"cutoff": 20.0, "lookahead": 0.0},
    "ASR k=20 0.1 s": {"cutoff": 20.0, "lookahead": 0.1},
    "ASR k=10 0.1 s": {"cutoff": 10.0, "lookahead": 0.1},
}


def seed(recording):
    stem = recording.path.stem
    return int(stem[1:4]) * 100 + int(stem[5:7])


def build(kind, **options):
    return lambda recording: [kind.from_recording(recording, seed=seed(recording), **options)]


def bad_pair(recording):
    return [BadChannels.from_recording(recording, names=["C3"], mode="flat", seed=seed(recording)),
            BadChannels.from_recording(recording, names=["C4"], mode="noisy", seed=seed(recording))]


CONDITIONS = {
    "clean": None,
    "blinks 75 uV": build(Blinks, amplitude=75e-6),
    "blinks 150 uV": build(Blinks, amplitude=150e-6),
    "blinks 300 uV": build(Blinks, amplitude=300e-6),
    "muscle 10 uV": build(Muscle, amplitude=10e-6),
    "muscle 30 uV": build(Muscle, amplitude=30e-6),
    "muscle 90 uV": build(Muscle, amplitude=90e-6),
    "line noise 20 uV": build(LineNoise, amplitude=20e-6),
    "line noise 100 uV": build(LineNoise, amplitude=100e-6),
    "line noise 500 uV": build(LineNoise, amplitude=500e-6),
    "drift 50 uV": build(Drift, amplitude=50e-6),
    "drift 200 uV": build(Drift, amplitude=200e-6),
    "drift 800 uV": build(Drift, amplitude=800e-6),
    "C3 flat": build(BadChannels, names=["C3"], mode="flat"),
    "C4 noisy": build(BadChannels, names=["C4"], mode="noisy"),
    "C3 flat + C4 noisy": bad_pair,
}


def cleaner(subject, scenarios, band, options):
    if options is None:
        return None
    path = Path(DEFAULT_ROOT) / f"S{subject:03d}" / f"S{subject:03d}R01.edf"
    recording = open_recording(path)
    data = recording.read(0, recording.n_samples)
    for scenario in scenarios(recording) if scenarios else ():
        data = scenario.transform(data, 0)
    asr = ASR(RATE, **options).calibrate(bandpass(data, RATE, band, "causal"))
    return asr.apply


def subject_data(job):
    subject, condition, method = job
    mne.set_log_level("error")
    scenarios, options = CONDITIONS[condition], METHODS[method]
    with threadpool_limits(1):
        loaded = {}
        for name, band in BANDS.items():
            trials, labels, channels, rate = load_trials(
                subject_files(subject), band=band, method="causal", scenarios=scenarios,
                cleaner=cleaner(subject, scenarios, band, options),
            )
            if rate != RATE:
                return None
            picks = [channels.index(c) for c in SENSORIMOTOR]
            loaded[name] = trials[:, picks]
    features = band_features(loaded["wide"], RATE, SENSORIMOTOR)[0]
    return subject, features, loaded["narrow"], labels


def load(pool, subjects, condition, method):
    results = [r for r in pool.map(subject_data, [(s, condition, method) for s in subjects]) if r]
    return ([r[1] for r in results], np.concatenate([r[2] for r in results]),
            [r[3] for r in results], [np.full(len(r[3]), r[0]) for r in results])


def train(data):
    features, narrow, labels, subjects = data
    X, y, groups = np.vstack(features), np.concatenate(labels), np.concatenate(subjects)
    folds = []
    for train_rows, test_rows in GroupKFold(10).split(X, y, groups):
        prior = (X[train_rows].mean(axis=0), X[train_rows].std(axis=0))
        scaled = np.vstack([running_standardize(f, *prior) for f in features])
        boosting = gradient_boosting().fit(scaled[train_rows], y[train_rows])
        csp = csp_lda().fit(narrow[train_rows], y[train_rows])
        folds.append((test_rows, prior, boosting, csp))
    return folds


def evaluate(folds, data):
    features, narrow, labels, subjects = data
    y, groups = np.concatenate(labels), np.concatenate(subjects)
    predictions = {"gradient boosting": np.empty_like(y), "CSP + LDA": np.empty_like(y)}
    for test_rows, prior, boosting, csp in folds:
        scaled = np.vstack([running_standardize(f, *prior) for f in features])
        predictions["gradient boosting"][test_rows] = boosting.predict(scaled[test_rows])
        predictions["CSP + LDA"][test_rows] = csp.predict(narrow[test_rows])
    return {
        decoder: {int(s): float(np.mean(p[groups == s] == y[groups == s])) for s in np.unique(groups)}
        for decoder, p in predictions.items()
    }


def main():
    mne.set_log_level("error")
    subjects = [s for s in range(1, 110) if all(p.is_file() for p in subject_files(s))]
    results = {}
    with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as pool:
        for method in METHODS:
            clean = load(pool, subjects, "clean", method)
            folds = train(clean)
            results[method] = {}
            print(f"\n{method} ({len(clean[2])} subjects)", flush=True)
            for condition in CONDITIONS:
                data = clean if condition == "clean" else load(pool, subjects, condition, method)
                results[method][condition] = evaluate(folds, data)
                cells = []
                for decoder, scores in results[method][condition].items():
                    reference = results["no ASR"]["clean"][decoder]
                    gap = summarize({k: v - reference[k] for k, v in scores.items()})
                    cells.append(f"{decoder} {summarize(scores)['mean']:.1%} "
                                 f"({gap['mean']:+.1%}, CI {gap['ci95'][0]:+.1%} to {gap['ci95'][1]:+.1%})")
                print(f"  {condition:20} " + "   ".join(cells), flush=True)

    output = Path("results/stress_scenarios.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
