import json
import sys
from pathlib import Path

import mne
import numpy as np

from neuromirror.decoding import (
    across_subjects,
    across_subjects_by_position,
    csp_lda,
    gradient_boosting,
    summarize,
)
from neuromirror.features import band_features, standardize
from neuromirror.motor_imagery import crop, load_dataset

RATE = 160.0
LENGTH_START = 0.5
LENGTHS = (0.5, 1.0, 2.0, 3.0)
STARTS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


def boosting_lengths(trials, channels, length):
    return np.vstack(
        [
            standardize(
                band_features(crop(t, RATE, LENGTH_START, length, LENGTH_START), RATE, channels)[0]
            )
            for t in trials
        ]
    )


def boosting_positions(trials, channels):
    per_position = [[] for _ in STARTS]
    for t in trials:
        blocks = [band_features(crop(t, RATE, start, 1.0), RATE, channels)[0] for start in STARTS]
        stacked = standardize(np.vstack(blocks))
        for i, block in enumerate(np.split(stacked, len(STARTS))):
            per_position[i].append(block)
    return [np.vstack(p) for p in per_position]


def show(title, summary):
    low, high = summary["ci95"]
    print(f"  {title:24} {summary['mean']:.1%}  (95% CI {low:.1%}-{high:.1%})")


def show_gap(title, gap):
    low, high = gap["ci95"]
    print(f"  {title:24} {gap['mean']:+.1%}  (95% CI {low:+.1%} to {high:+.1%})")


def main():
    mne.set_log_level("error")
    results = {"length": {}, "time": {}}

    wide, labels, subjects, channels, _ = load_dataset((1.0, 40.0), "causal")
    narrow, _, _, _, _ = load_dataset((8.0, 30.0), "causal")
    y, groups = np.concatenate(labels), np.concatenate(subjects)
    all_narrow = np.concatenate(narrow)
    print(f"Window length: {len(np.unique(groups))} subjects, {len(y)} trials, windows start {LENGTH_START} s after the cue")
    for name, model in (("gradient boosting", gradient_boosting), ("CSP + LDA", csp_lda)):
        print(f"\n{name}")
        by_length = {}
        for length in LENGTHS:
            if name == "gradient boosting":
                X = boosting_lengths(wide, channels, length)
            else:
                X = crop(all_narrow, RATE, LENGTH_START, length, LENGTH_START)
            by_length[length] = across_subjects(model(), X, y, groups)
            show(f"{LENGTH_START}-{LENGTH_START + length} s", summarize(by_length[length]))
        full = by_length[3.0]
        for length in LENGTHS[:-1]:
            show_gap(f"{length} s minus 3 s", summarize({s: by_length[length][s] - full[s] for s in full}))
        results["length"][name] = {str(k): v for k, v in by_length.items()}

    wide, labels, subjects, channels, _ = load_dataset((1.0, 40.0), "causal", tmin=0.0, tmax=4.0)
    narrow, _, _, _, _ = load_dataset((8.0, 30.0), "causal", tmin=0.0, tmax=4.0)
    y, groups = np.concatenate(labels), np.concatenate(subjects)
    all_narrow = np.concatenate(narrow)
    print(f"\nTime course: {len(y)} trials, 1 s windows")
    for name, model in (("gradient boosting", gradient_boosting), ("CSP + LDA", csp_lda)):
        print(f"\n{name}")
        if name == "gradient boosting":
            positions = boosting_positions(wide, channels)
        else:
            positions = [crop(all_narrow, RATE, start, 1.0) for start in STARTS]
        by_time = across_subjects_by_position(model(), positions, y, groups)
        for start, scores in zip(STARTS, by_time):
            show(f"{start:.1f}-{start + 1.0:.1f} s", summarize(scores))
        results["time"][name] = {f"{s:.1f}-{s + 1.0:.1f}": v for s, v in zip(STARTS, by_time)}

    output = Path("results/window_length.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
