import json
import sys
from pathlib import Path

import mne
import numpy as np

from neuromirror.decoding import (
    across_subjects_predictions,
    csp_lda,
    gradient_boosting,
    subject_scores,
    summarize,
)
from neuromirror.features import band_features, running_standardize, standardize
from neuromirror.motor_imagery import load_dataset

RATE = 160.0
SENSORIMOTOR = [p + s for p in ("Fc", "C", "Cp") for s in ("5", "3", "1", "z", "2", "4", "6")]
PARTS = {"trials 1-5": (0, 5), "trials 6-15": (5, 15), "trials 16-30": (15, 30), "trials 31-45": (30, 45)}
SCHEMES = ("whole session", "running", "none")


def running(per_subject):
    def prepare(X, train):
        prior_mean, prior_std = X[train].mean(axis=0), X[train].std(axis=0)
        return np.vstack([running_standardize(f, prior_mean, prior_std) for f in per_subject])
    return prepare


def boosting(trials, channels, names, y, groups, position):
    picks = [channels.index(name) for name in names]
    per_subject = [band_features(t[:, picks], RATE, names)[0] for t in trials]
    raw = np.vstack(per_subject)
    inputs = {
        "whole session": (np.vstack([standardize(f) for f in per_subject]), None),
        "running": (raw, running(per_subject)),
        "none": (raw, None),
    }
    results = {}
    for scheme, (X, prepare) in inputs.items():
        predictions = across_subjects_predictions(gradient_boosting(), X, y, groups, prepare)
        results[scheme] = {"all trials": subject_scores(predictions, y, groups)}
        for part, (low, high) in PARTS.items():
            mask = (position >= low) & (position < high)
            results[scheme][part] = subject_scores(predictions, y, groups, mask)
    return results


def main():
    mne.set_log_level("error")
    wide, labels, subjects, channels, _ = load_dataset((1.0, 40.0), "causal")
    narrow, _, _, _, _ = load_dataset((8.0, 30.0), "causal")
    y, groups = np.concatenate(labels), np.concatenate(subjects)
    position = np.concatenate([np.arange(len(l)) for l in labels])
    print(f"{len(np.unique(groups))} subjects, {len(y)} trials, causal filter, 0.5-3.5 s")

    results = {}
    for label, names in (("sensorimotor", SENSORIMOTOR), ("all 64", channels)):
        results[label] = boosting(wide, channels, names, y, groups, position)
        picks = [channels.index(name) for name in names]
        csp = across_subjects_predictions(csp_lda(), np.concatenate(narrow)[:, picks], y, groups)
        results[label]["CSP + LDA"] = {"all trials": subject_scores(csp, y, groups)}

    for label, table in results.items():
        print(f"\n{label} channels, gradient boosting")
        print("  scaling        " + "".join(f"{c:>15}" for c in ["all trials", *PARTS]))
        for scheme in SCHEMES:
            cells = [f"{summarize(table[scheme][c])['mean']:.1%}" for c in ["all trials", *PARTS]]
            print(f"  {scheme:15}" + "".join(f"{c:>15}" for c in cells))
        for scheme in ("running", "none"):
            gap = {s: table[scheme]["all trials"][s] - table["whole session"]["all trials"][s]
                   for s in table[scheme]["all trials"]}
            g = summarize(gap)
            print(f"  {scheme} minus whole session: {g['mean']:+.1%} "
                  f"(95% CI {g['ci95'][0]:+.1%} to {g['ci95'][1]:+.1%})")
        c = summarize(table["CSP + LDA"]["all trials"])
        print(f"  CSP + LDA reference: {c['mean']:.1%} (95% CI {c['ci95'][0]:.1%}-{c['ci95'][1]:.1%})")

    output = Path("results/running_normalization.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
