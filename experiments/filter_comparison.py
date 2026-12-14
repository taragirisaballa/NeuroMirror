import json
import sys
from pathlib import Path

import mne
import numpy as np
from scipy.stats import binomtest

from neuromirror.decoding import across_subjects, csp_lda, gradient_boosting, summarize
from neuromirror.features import band_features, standardize
from neuromirror.motor_imagery import FILTERS, load_dataset


def scores_for(method):
    trials, labels, subjects, channels, _ = load_dataset((1.0, 40.0), method)
    X = np.vstack([standardize(band_features(t, 160.0, channels)[0]) for t in trials])
    y, groups = np.concatenate(labels), np.concatenate(subjects)
    boosting = across_subjects(gradient_boosting(), X, y, groups)
    trials, labels, subjects, _, _ = load_dataset((8.0, 30.0), method)
    csp = across_subjects(
        csp_lda(), np.concatenate(trials), np.concatenate(labels), np.concatenate(subjects)
    )
    counts = dict(zip(*np.unique(groups, return_counts=True)))
    return {"gradient boosting": boosting, "CSP + LDA": csp}, counts


def line(title, summary):
    low, high = summary["ci95"]
    return f"  {title:34} {summary['mean']:+.1%}  (95% CI {low:+.1%} to {high:+.1%}, {summary['subjects']} subjects)"


def main():
    mne.set_log_level("error")
    results, counts = {}, None
    for method in FILTERS:
        results[method], counts = scores_for(method)
    output = Path("results/filter_comparison.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=1))
    for decoder in ("gradient boosting", "CSP + LDA"):
        print(f"\n{decoder}, across subjects")
        for method in FILTERS:
            s = summarize(results[method][decoder])
            low, high = s["ci95"]
            print(f"  {method:11} {s['mean']:.1%}  (95% CI {low:.1%}-{high:.1%})")
        reference = results["zero_phase"][decoder]
        live = results["causal"][decoder]
        gap = {s: live[s] - reference[s] for s in reference}
        print(line("causal minus zero-phase, all", summarize(gap)))
        good = [
            s for s in reference
            if binomtest(
                round((reference[s] + live[s]) / 2 * counts[s]), counts[s], 0.5, alternative="greater"
            ).pvalue < 0.05
        ]
        if len(good) > 1:
            print(line("same, above chance (both filters)", summarize({s: gap[s] for s in good})))


if __name__ == "__main__":
    sys.exit(main())
