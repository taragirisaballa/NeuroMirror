import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from neuromirror import open_recording
from neuromirror.decoding import summarize
from neuromirror.features import BANDS, band_features, running_standardize
from neuromirror.motor_imagery import LABELS, bandpass, subject_files
from neuromirror.riemann import RunningMean, covariances, mean, tangent_vectors
from neuromirror.self_paced import window_ends, window_labels
from self_paced import LENGTH, STEP, model, trigger_results
from stress_scenarios import RATE, SENSORIMOTOR

TRIAL = (round(0.5 * RATE), round(3.5 * RATE))
BROAD = (8.0, 30.0)
FILTER_BANK = dict(BANDS)
DECODERS = (
    "band power + boosting",
    "tangent space 8-30 Hz",
    "tangent space 8-30 Hz, re-centered",
    "tangent space filter bank, re-centered",
)


def prepare(raw, band, picks):
    data = bandpass(raw, RATE, band, "causal")
    return (data - data.mean(axis=0))[picks]


def recentered(window_covs, trial_covs, trial_window, running):
    refs = []
    for c in window_covs:
        running.update(c)
        refs.append(running.value)
    refs = np.stack(refs)
    return (np.stack([tangent_vectors(c, r) for c, r in zip(window_covs, refs)]),
            np.stack([tangent_vectors(c, refs[i]) for c, i in zip(trial_covs, trial_window)]))


def subject_data(subject):
    mne.set_log_level("error")
    runs = []
    running = {name: RunningMean(len(SENSORIMOTOR)) for name in ("broad", *FILTER_BANK)}
    with threadpool_limits(1):
        for path in subject_files(subject):
            recording = open_recording(path)
            if recording.sampling_rate != RATE:
                return None
            names = [c.name for c in recording.channels]
            picks = [names.index(c) for c in SENSORIMOTOR]
            raw = recording.read(0, recording.n_samples)
            ends = window_ends(recording.n_samples, LENGTH, STEP)
            cues = [(round(e.onset * RATE), LABELS[e.label]) for e in recording.events
                    if e.label in LABELS and round(e.onset * RATE) + TRIAL[1] <= recording.n_samples]
            decisions = np.array([cue + TRIAL[1] for cue, _ in cues])
            trial_window = np.searchsorted(ends, decisions, side="right") - 1

            def cut(data):
                return (np.stack([data[:, e - LENGTH : e] for e in ends]),
                        np.stack([data[:, cue + TRIAL[0] : cue + TRIAL[1]] for cue, _ in cues]))

            windows, trials = cut(prepare(raw, (1.0, 40.0), picks))
            run = {
                "features": band_features(windows, RATE, SENSORIMOTOR)[0],
                "trial_features": band_features(trials, RATE, SENSORIMOTOR)[0],
                "labels": window_labels(ends, LENGTH, RATE, recording.events),
                "trial_labels": np.array([label for _, label in cues]),
                "times": ends / RATE,
                "events": [(e.onset, e.duration, e.label) for e in recording.events],
                "duration": recording.n_samples / RATE,
            }
            for name, band in (("broad", BROAD), *FILTER_BANK.items()):
                windows, trials = cut(prepare(raw, band, picks))
                window_covs, trial_covs = covariances(windows), covariances(trials)
                if name == "broad":
                    run["window_covs"], run["trial_covs"] = window_covs, trial_covs
                tangent = recentered(window_covs, trial_covs, trial_window, running[name])
                run[f"window_tangent/{name}"], run[f"trial_tangent/{name}"] = tangent
            runs.append(run)
    return subject, runs


def linear():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def inputs(decoder, run, kind, reference=None):
    if decoder == "tangent space 8-30 Hz":
        return tangent_vectors(run[f"{kind}_covs"], reference)
    if decoder == "tangent space 8-30 Hz, re-centered":
        return run[f"{kind}_tangent/broad"]
    return np.hstack([run[f"{kind}_tangent/{name}"] for name in FILTER_BANK])


def stacked(loaded, subjects, key):
    return np.vstack([r[key] for s in subjects for r in loaded[s]])


def evaluate(decoder, loaded, groups, folds):
    trial_scores, window = {}, {"accuracy": {}, "rest_auc": {}, "left_right": {}}
    for train, test in folds:
        train_ids, test_ids = groups[train], groups[test]
        if decoder == "band power + boosting":
            def scaled(s, key, prior):
                rows = running_standardize(np.vstack([r[key] for r in loaded[s]]), *prior)
                return np.split(rows, np.cumsum([len(r[key]) for r in loaded[s]])[:-1])

            prepared = {}
            for kind, key in (("trial", "trial_features"), ("window", "features")):
                raw = stacked(loaded, train_ids, key)
                prior = (raw.mean(axis=0), raw.std(axis=0))
                for s in (*train_ids, *test_ids):
                    for r, rows in zip(loaded[s], scaled(s, key, prior)):
                        prepared[s, id(r), kind] = rows

            def get(s, r, kind):
                return prepared[s, id(r), kind]
            fresh = model
        else:
            reference = None
            if decoder == "tangent space 8-30 Hz":
                reference = {kind: mean(stacked(loaded, train_ids, f"{kind}_covs")[::step])
                             for kind, step in (("trial", 1), ("window", 8))}

            def get(s, r, kind):
                return inputs(decoder, r, kind, None if reference is None else reference[kind])
            fresh = linear

        X = np.vstack([get(s, r, "trial") for s in train_ids for r in loaded[s]])
        y = np.concatenate([r["trial_labels"] for s in train_ids for r in loaded[s]])
        fitted = fresh().fit(X, y)
        for s in test_ids:
            predicted = np.concatenate([fitted.predict(get(s, r, "trial")) for r in loaded[s]])
            truth = np.concatenate([r["trial_labels"] for r in loaded[s]])
            trial_scores[int(s)] = float(np.mean(predicted == truth))

        X, y = [], []
        for s in train_ids:
            for r in loaded[s]:
                keep = r["labels"] >= 0
                X.append(get(s, r, "window")[keep]), y.append(r["labels"][keep])
        fitted = fresh().fit(np.vstack(X), np.concatenate(y))
        for s in test_ids:
            proba, labels = [], []
            for r in loaded[s]:
                r["proba"] = fitted.predict_proba(get(s, r, "window"))
                keep = r["labels"] >= 0
                proba.append(r["proba"][keep]), labels.append(r["labels"][keep])
            proba, labels = np.vstack(proba), np.concatenate(labels)
            task = labels > 0
            window["accuracy"][int(s)] = float(np.mean(proba.argmax(axis=1) == labels))
            window["rest_auc"][int(s)] = float(roc_auc_score(task, 1 - proba[:, 0]))
            window["left_right"][int(s)] = float(
                np.mean(proba[task, 1:].argmax(axis=1) + 1 == labels[task]))
    return trial_scores, window


def paired(a, b):
    return summarize({s: a[s] - b[s] for s in a})


def main():
    mne.set_log_level("error")
    subjects = [s for s in range(1, 110) if all(p.is_file() for p in subject_files(s))]
    with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as pool:
        loaded = dict(r for r in pool.map(subject_data, subjects) if r)
    ids = sorted(loaded)
    groups = np.array(ids)
    folds = list(GroupKFold(10).split(groups, groups, groups))

    results, baseline = {}, None
    only = sys.argv[1:] or DECODERS
    for decoder in DECODERS:
        if decoder not in only and decoder != DECODERS[0]:
            continue
        trials, window = evaluate(decoder, loaded, groups, folds)
        entry = {"trials_left_right": summarize(trials),
                 **{f"windows_{k}": summarize(v) for k, v in window.items()}}
        if baseline is None:
            baseline = (trials, window)
        else:
            entry["trials_gain"] = paired(trials, baseline[0])
            entry.update({f"windows_{k}_gain": paired(v, baseline[1][k]) for k, v in window.items()})
        print(f"\n{decoder}: trials L/R {entry['trials_left_right']['mean']:.1%}, "
              f"1 s windows 3-class {entry['windows_accuracy']['mean']:.1%}, "
              f"rest vs task AUC {entry['windows_rest_auc']['mean']:.3f}, "
              f"L/R {entry['windows_left_right']['mean']:.1%}", flush=True)
        for key in [k for k in entry if k.endswith("_gain")]:
            low, high = entry[key]["ci95"]
            print(f"  {key}: {entry[key]['mean']:+.3f} (CI {low:+.3f} to {high:+.3f})")
        if decoder in only:
            entry["self_paced"] = trigger_results(loaded, ids, folds)
        results[decoder] = entry

    output = Path("results/decoder_comparison.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
