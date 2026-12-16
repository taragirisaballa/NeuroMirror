import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from neuromirror import open_recording
from neuromirror.decoding import summarize
from neuromirror.features import band_features, running_standardize
from neuromirror.motor_imagery import bandpass, subject_files
from neuromirror.self_paced import (CusumTrigger, DwellTrigger, run_trigger, score_commands,
                                    window_ends, window_labels)
from stress_scenarios import RATE, SENSORIMOTOR

LENGTH, STEP = round(1.0 * RATE), round(0.25 * RATE)
REFRACTORY = 4
TARGETS = (0.5, 1.0, 2.0, 4.0)
TRIGGERS = {
    "CUSUM": (CusumTrigger, np.geomspace(0.2, 60, 40)),
    "dwell 1 s": (DwellTrigger, np.linspace(0.3, 0.97, 40)),
}


def subject_windows(subject):
    mne.set_log_level("error")
    runs = []
    with threadpool_limits(1):
        for path in subject_files(subject):
            recording = open_recording(path)
            if recording.sampling_rate != RATE:
                return None
            names = [c.name for c in recording.channels]
            data = bandpass(recording.read(0, recording.n_samples), RATE, (1.0, 40.0), "causal")
            data = (data - data.mean(axis=0))[[names.index(c) for c in SENSORIMOTOR]]
            ends = window_ends(recording.n_samples, LENGTH, STEP)
            windows = np.stack([data[:, e - LENGTH : e] for e in ends])
            runs.append({
                "features": band_features(windows, RATE, SENSORIMOTOR)[0],
                "labels": window_labels(ends, LENGTH, RATE, recording.events),
                "times": ends / RATE,
                "events": [(e.onset, e.duration, e.label) for e in recording.events],
                "duration": recording.n_samples / RATE,
            })
    return subject, runs


class Event:
    def __init__(self, onset, duration, label):
        self.onset, self.duration, self.label = onset, duration, label


def model():
    return make_pipeline(SelectKBest(f_classif, k=10),
                         HistGradientBoostingClassifier(min_samples_leaf=5, random_state=0))


def score(trigger, runs_by_subject, subjects):
    total = {"tasks": 0, "hits": 0, "wrong": 0, "false": 0, "rest_minutes": 0.0}
    per_subject, delays = {}, []
    for s in subjects:
        mine = {"tasks": 0, "hits": 0, "wrong": 0, "false": 0, "rest_minutes": 0.0}
        for run in runs_by_subject[s]:
            commands = run_trigger(trigger, run["proba"], run["times"])
            result = score_commands(commands, [Event(*e) for e in run["events"]], run["duration"])
            delays += result.pop("delays")
            for key in mine:
                mine[key] += result[key]
        per_subject[s] = mine
        for key in total:
            total[key] += mine[key]
    return total, per_subject, delays


def random_commands(runs_by_subject, subjects, per_subject, seed=0):
    rng = np.random.default_rng(seed)
    hits = wrong = tasks = 0
    for s in subjects:
        count = per_subject[s]["hits"] + per_subject[s]["wrong"] + per_subject[s]["false"]
        runs = runs_by_subject[s]
        for _ in range(20):
            for i, run in enumerate(runs):
                n = rng.binomial(count, 1 / len(runs))
                commands = sorted(zip(rng.uniform(1.0, run["duration"], n).tolist(),
                                      rng.integers(1, 3, n).tolist()))
                result = score_commands(commands, [Event(*e) for e in run["events"]], run["duration"])
                hits, wrong, tasks = hits + result["hits"], wrong + result["wrong"], tasks + result["tasks"]
    return hits / tasks, wrong / tasks


def main():
    mne.set_log_level("error")
    subjects = [s for s in range(1, 110) if all(p.is_file() for p in subject_files(s))]
    with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as pool:
        loaded = dict(r for r in pool.map(subject_windows, subjects) if r)
    ids = sorted(loaded)
    groups = np.array(ids)
    folds = list(GroupKFold(10).split(groups, groups, groups))

    window_accuracy = {}
    for k, (train, test) in enumerate(folds):
        train_ids, test_ids = groups[train], groups[test]
        raw = np.vstack([r["features"] for s in train_ids for r in loaded[s]])
        prior = (raw.mean(axis=0), raw.std(axis=0))

        def scaled(s):
            stacked = running_standardize(np.vstack([r["features"] for r in loaded[s]]), *prior)
            return np.split(stacked, np.cumsum([len(r["features"]) for r in loaded[s]])[:-1])

        X, y = [], []
        for s in train_ids:
            for run, rows in zip(loaded[s], scaled(s)):
                keep = run["labels"] >= 0
                X.append(rows[keep]), y.append(run["labels"][keep])
        fitted = model().fit(np.vstack(X), np.concatenate(y))
        for s in test_ids:
            right = total = 0
            for run, rows in zip(loaded[s], scaled(s)):
                run["proba"] = fitted.predict_proba(rows)
                keep = run["labels"] >= 0
                right += np.sum(fitted.classes_[run["proba"][keep].argmax(axis=1)] == run["labels"][keep])
                total += keep.sum()
            window_accuracy[int(s)] = right / total
        print(f"fold {k + 1}/10", flush=True)

    results = {"window_accuracy_3_class": summarize(window_accuracy)}
    print(f"\nwindow-by-window accuracy, rest / left / right: {results['window_accuracy_3_class']['mean']:.1%}"
          f" (chance about 50% by always saying rest)")
    results.update(trigger_results(loaded, ids, folds))

    output = Path("results/self_paced.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=1))


def trigger_results(loaded, ids, folds):
    groups = np.array(ids)
    fold_of = {int(groups[i]): k for k, (_, test) in enumerate(folds) for i in test}
    results = {}
    keys = ("tasks", "hits", "wrong", "false", "rest_minutes")
    for name, (kind, grid) in TRIGGERS.items():
        table = {}
        for value in grid:
            _, mine, _ = score(kind(value, refractory=REFRACTORY), loaded, ids)
            table[float(value)] = mine
        for target in TARGETS:
            outcome = dict.fromkeys(keys, 0)
            per_subject, delays, chosen = {}, [], []
            for k, (_, test) in enumerate(folds):
                others = [s for s in ids if fold_of[s] != k]
                threshold = float(grid[-1])
                for value in grid:
                    rows = [table[float(value)][s] for s in others]
                    if sum(r["false"] for r in rows) / sum(r["rest_minutes"] for r in rows) <= target:
                        threshold = float(value)
                        break
                chosen.append(threshold)
                total, mine, d = score(kind(threshold, refractory=REFRACTORY), loaded, [int(s) for s in groups[test]])
                per_subject.update(mine)
                delays += d
                for key in keys:
                    outcome[key] += total[key]
            chance_hit, chance_wrong = random_commands(loaded, ids, per_subject)
            entry = {
                "target_false_per_minute": target,
                "false_per_minute": outcome["false"] / outcome["rest_minutes"],
                "hit_rate": outcome["hits"] / outcome["tasks"],
                "wrong_rate": outcome["wrong"] / outcome["tasks"],
                "random_hit_rate": chance_hit,
                "random_wrong_rate": chance_wrong,
                "median_delay": float(np.median(delays)) if delays else None,
                "thresholds": chosen,
                "per_subject_hit_rate": summarize({s: v["hits"] / v["tasks"] for s, v in per_subject.items()}),
            }
            results[f"{name} | {target:g} per minute"] = entry
            delay = "none" if entry["median_delay"] is None else f"{entry['median_delay']:.2f} s"
            print(f"  {name:9} target {target:g}/min: false {entry['false_per_minute']:.2f}/min, "
                  f"hit {entry['hit_rate']:.1%} (random {chance_hit:.1%}), "
                  f"wrong class {entry['wrong_rate']:.1%} (random {chance_wrong:.1%}), median delay {delay}",
                  flush=True)
    return results


if __name__ == "__main__":
    sys.exit(main())
