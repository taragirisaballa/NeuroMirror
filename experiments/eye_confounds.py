import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from neuromirror.decoding import csp_lda, gradient_boosting, summarize
from neuromirror.features import band_features, running_standardize
from neuromirror.motor_imagery import load_trials, subject_files
from neuromirror.scenarios import CueBlinks, Saccades
from stress_scenarios import BANDS, RATE, SENSORIMOTOR, seed


def build(kind, **options):
    return lambda recording: [kind.from_recording(recording, seed=seed(recording), **options)]


CONDITIONS = {
    "clean": None,
    "cue blinks 150 uV": build(CueBlinks, amplitude=150e-6),
    "blinks mostly on T1 150 uV": build(CueBlinks, amplitude=150e-6, probability={"T1": 0.8, "T2": 0.2}),
    "saccades 25 uV": build(Saccades, amplitude=25e-6),
    "saccades 50 uV": build(Saccades, amplitude=50e-6),
    "saccades 100 uV": build(Saccades, amplitude=100e-6),
}


WINDOWS = {"0.5-3.5 s": (0.5, 3.5), "0-3 s": (0.0, 3.0)}


def subject_data(job):
    subject, condition, window = job
    mne.set_log_level("error")
    loaded = {}
    with threadpool_limits(1):
        for name, band in BANDS.items():
            trials, labels, channels, rate = load_trials(
                subject_files(subject), *WINDOWS[window], band=band, method="causal",
                scenarios=CONDITIONS[condition])
            if rate != RATE:
                return None
            loaded[name] = trials
    picks = [channels.index(c) for c in SENSORIMOTOR]
    return (subject, labels, band_features(loaded["wide"][:, picks], RATE, SENSORIMOTOR)[0],
            band_features(loaded["wide"], RATE, channels)[0], loaded["narrow"][:, picks])


def load(pool, subjects, condition, window):
    results = [r for r in pool.map(subject_data, [(s, condition, window) for s in subjects]) if r]
    return {
        "y": np.concatenate([r[1] for r in results]),
        "groups": np.concatenate([np.full(len(r[1]), r[0]) for r in results]),
        "sensorimotor": np.vstack([r[2] for r in results]),
        "all channels": np.vstack([r[3] for r in results]),
        "narrow": np.concatenate([r[4] for r in results]),
    }


def scale(features, groups, prior):
    return np.vstack([running_standardize(features[groups == s], *prior) for s in np.unique(groups)])


def run(train_data, test_sets):
    y, groups = train_data["y"], train_data["groups"]
    predictions = {(d, t): np.empty_like(y) for d in DECODERS for t in test_sets}
    for train, test in GroupKFold(10).split(y, y, groups):
        for decoder in ("GB sensorimotor", "GB all channels"):
            key = "sensorimotor" if decoder == "GB sensorimotor" else "all channels"
            features = train_data[key]
            prior = (features[train].mean(axis=0), features[train].std(axis=0))
            model = gradient_boosting().fit(scale(features, groups, prior)[train], y[train])
            for name, data in test_sets.items():
                predictions[decoder, name][test] = model.predict(scale(data[key], groups, prior)[test])
        csp = csp_lda().fit(train_data["narrow"][train], y[train])
        for name, data in test_sets.items():
            predictions["CSP sensorimotor", name][test] = csp.predict(data["narrow"][test])
    return {key: {int(s): float(np.mean(p[groups == s] == y[groups == s])) for s in np.unique(groups)}
            for key, p in predictions.items()}


DECODERS = ("GB sensorimotor", "CSP sensorimotor", "GB all channels")


def report(window, condition, scores, results):
    print(f"\nwindow {window}, {condition}", flush=True)
    for decoder in DECODERS:
        same, on_clean = scores[decoder, "same"], scores[decoder, "clean"]
        base = results[window]["clean"][f"{decoder} | tested on same"]
        inflation = summarize({s: same[s] - base[s] for s in same})
        reliance = summarize({s: on_clean[s] - same[s] for s in same})
        print(f"  {decoder:17} {summarize(same)['mean']:.1%}  vs clean {inflation['mean']:+.1%} "
              f"(CI {inflation['ci95'][0]:+.1%} to {inflation['ci95'][1]:+.1%})"
              f"  | then tested on clean {reliance['mean']:+.1%} "
              f"(CI {reliance['ci95'][0]:+.1%} to {reliance['ci95'][1]:+.1%})", flush=True)


def main():
    mne.set_log_level("error")
    subjects = [s for s in range(1, 110) if all(p.is_file() for p in subject_files(s))]
    results = {}
    with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as pool:
        for window in WINDOWS:
            results[window] = {}
            clean = load(pool, subjects, "clean", window)
            for condition in CONDITIONS:
                data = clean if condition == "clean" else load(pool, subjects, condition, window)
                if not (np.array_equal(data["y"], clean["y"]) and np.array_equal(data["groups"], clean["groups"])):
                    raise RuntimeError("trial order changed between conditions")
                scores = run(data, {"same": data, "clean": clean})
                results[window][condition] = {f"{d} | tested on {t}": v for (d, t), v in scores.items()}
                report(window, condition, scores, results)

    output = Path("results/eye_confounds.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
