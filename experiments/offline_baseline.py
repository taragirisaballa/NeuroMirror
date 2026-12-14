import collections
import sys

import mne
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GroupKFold

from neuromirror.decoding import (
    across_subjects,
    csp_lda,
    gradient_boosting,
    summarize,
    within_subjects,
)
from neuromirror.features import band_features, standardize
from neuromirror.motor_imagery import load_trials, subject_files
from neuromirror.recording import RecordingError


def load_all(band):
    trials, labels, subjects, skipped = [], [], [], {}
    names = None
    for subject in range(1, 110):
        paths = subject_files(subject)
        if not all(path.is_file() for path in paths):
            skipped[subject] = "files missing"
            continue
        try:
            X, y, channels, rate = load_trials(paths, band=band)
        except (RecordingError, ValueError) as error:
            skipped[subject] = str(error)
            continue
        if rate != 160.0:
            skipped[subject] = f"sampled at {rate} Hz"
            continue
        trials.append(X)
        labels.append(y)
        subjects.append(np.full(len(y), subject))
        names = channels
    return trials, labels, subjects, names, skipped


def top_features(X, y, subjects, names, folds=10, k=10):
    counts = collections.Counter()
    for train, _ in GroupKFold(folds).split(X, y, subjects):
        selector = SelectKBest(f_classif, k=k).fit(X[train], y[train])
        counts.update(np.array(names)[selector.get_support()])
    return counts.most_common(k)


def show(title, summary):
    low, high = summary["ci95"]
    print(
        f"{title:38} {summary['mean']:.1%}  (95% CI {low:.1%}-{high:.1%}, "
        f"range {summary['min']:.0%}-{summary['max']:.0%}, {summary['subjects']} subjects)"
    )


def main():
    mne.set_log_level("error")
    trials, labels, subjects, channels, skipped = load_all((1.0, 40.0))
    for subject, reason in skipped.items():
        print(f"skipped subject {subject}: {reason}")
    rate = 160.0
    features = [standardize(band_features(X, rate, channels)[0]) for X in trials]
    feature_names = band_features(trials[0][:1], rate, channels)[1]
    X = np.vstack(features)
    y = np.concatenate(labels)
    groups = np.concatenate(subjects)
    print(f"\n{len(np.unique(groups))} subjects, {len(y)} trials, {X.shape[1]} features, "
          f"{np.mean(y == 0):.0%} left\n")
    show("Gradient boosting, across subjects", summarize(across_subjects(gradient_boosting(), X, y, groups)))
    show("Gradient boosting, within subjects", summarize(within_subjects(gradient_boosting(), X, y, groups)))

    csp_trials, csp_labels, csp_subjects, _, _ = load_all((8.0, 30.0))
    T = np.concatenate(csp_trials)
    show("CSP + LDA, across subjects", summarize(across_subjects(csp_lda(), T, np.concatenate(csp_labels), np.concatenate(csp_subjects))))
    show("CSP + LDA, within subjects", summarize(within_subjects(csp_lda(), T, np.concatenate(csp_labels), np.concatenate(csp_subjects))))

    print("\nTop 10 features (times chosen in 10 training splits):")
    for name, count in top_features(X, y, groups, feature_names):
        print(f"  {name:28} {count}")


if __name__ == "__main__":
    sys.exit(main())
