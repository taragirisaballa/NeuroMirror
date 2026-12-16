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
from neuromirror.bad_channels import BadChannelRepair
from neuromirror.decoding import csp_lda, gradient_boosting, summarize
from neuromirror.features import band_features, running_standardize
from neuromirror.motor_imagery import load_trials, subject_files
from stress_scenarios import BANDS, RATE, SENSORIMOTOR

LOST = [(c,) for c in SENSORIMOTOR] + [("C3", "C4")]
CSP_LOST = [("C3",), ("C4",), ("C3", "C4")]


def subject_data(subject):
    mne.set_log_level("error")
    names = [c.name for c in open_recording(subject_files(subject)[0]).channels]
    repair = BadChannelRepair(RATE, names)
    features, narrow = {}, {}
    with threadpool_limits(1):
        for lost in [()] + LOST:
            matrix = repair.repair_matrix(np.isin(names, lost))
            cleaner = (lambda data: matrix @ data) if lost else None
            for band_name in ("wide", "narrow") if lost in [()] + CSP_LOST else ("wide",):
                trials, labels, channels, rate = load_trials(
                    subject_files(subject), band=BANDS[band_name], method="causal", cleaner=cleaner)
                if rate != RATE:
                    return None
                trials = trials[:, [channels.index(c) for c in SENSORIMOTOR]]
                if band_name == "wide":
                    features[lost] = band_features(trials, RATE, SENSORIMOTOR)[0]
                else:
                    narrow[lost] = trials
    return subject, labels, features, narrow


def columns_without(lost):
    names = band_features(np.random.default_rng(0).standard_normal((1, len(SENSORIMOTOR), 480)), RATE, SENSORIMOTOR)[1]
    return np.array([name.split("/")[0] not in lost for name in names])


def scale(features, subjects, prior):
    return np.vstack([running_standardize(features[subjects == s], *prior) for s in np.unique(subjects)])


def main():
    mne.set_log_level("error")
    subjects = [s for s in range(1, 110) if all(p.is_file() for p in subject_files(s))]
    with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as pool:
        loaded = [r for r in pool.map(subject_data, subjects) if r]
    y = np.concatenate([r[1] for r in loaded])
    groups = np.concatenate([np.full(len(r[1]), r[0]) for r in loaded])
    features = {v: np.vstack([r[2][v] for r in loaded]) for v in [()] + LOST}
    narrow = {v: np.concatenate([r[3][v] for r in loaded]) for v in [()] + CSP_LOST}
    singles = [v for v in LOST if len(v) == 1]
    rng = np.random.default_rng(0)
    pick = rng.integers(len(singles), size=len(y))

    methods = ("standard", "dropout training", "reduced")
    predictions = {(m, v): np.empty_like(y) for m in methods for v in [()] + LOST}
    csp_predictions = {(m, v): np.empty_like(y) for m in ("standard", "reduced") for v in [()] + CSP_LOST}
    for fold, (train, test) in enumerate(GroupKFold(10).split(features[()], y, groups)):
        prior = (features[()][train].mean(axis=0), features[()][train].std(axis=0))
        scaled = {v: scale(f, groups, prior) for v, f in features.items()}
        standard = gradient_boosting().fit(scaled[()][train], y[train])
        augmented = np.array([scaled[singles[k]][i] for i, k in zip(train, pick[train])])
        dropout = gradient_boosting().fit(np.vstack([scaled[()][train], augmented]),
                                          np.concatenate([y[train], y[train]]))
        for v in [()] + LOST:
            predictions["standard", v][test] = standard.predict(scaled[v][test])
            predictions["dropout training", v][test] = dropout.predict(scaled[v][test])
            if v:
                keep = columns_without(v)
                reduced = gradient_boosting().fit(scaled[()][train][:, keep], y[train])
                predictions["reduced", v][test] = reduced.predict(scaled[v][test][:, keep])
            else:
                predictions["reduced", v][test] = predictions["standard", v][test]
        csp = csp_lda().fit(narrow[()][train], y[train])
        for v in [()] + CSP_LOST:
            csp_predictions["standard", v][test] = csp.predict(narrow[v][test])
            if v:
                rows = [i for i, c in enumerate(SENSORIMOTOR) if c not in v]
                reduced = csp_lda().fit(narrow[()][train][:, rows], y[train])
                csp_predictions["reduced", v][test] = reduced.predict(narrow[v][test][:, rows])
            else:
                csp_predictions["reduced", v][test] = csp_predictions["standard", v][test]
        print(f"fold {fold + 1}/10", flush=True)

    def per_subject(p):
        return {int(s): float(np.mean(p[groups == s] == y[groups == s])) for s in np.unique(groups)}

    scores = {f"{m} | {'+'.join(v) or 'none lost'}": per_subject(p) for (m, v), p in predictions.items()}
    csp_scores = {f"{m} | {'+'.join(v) or 'none lost'}": per_subject(p) for (m, v), p in csp_predictions.items()}
    reference, csp_reference = scores["standard | none lost"], csp_scores["standard | none lost"]

    def gap(values, base):
        g = summarize({k: values[k] - base[k] for k in values})
        return f"{g['mean']:+.1%} (CI {g['ci95'][0]:+.1%} to {g['ci95'][1]:+.1%})"

    print(f"\ngradient boosting, standard on clean: {summarize(reference)['mean']:.1%}")
    for m in methods:
        average = {s: np.mean([scores[f"{m} | {v[0]}"][s] for v in singles]) for s in reference}
        each = {v[0]: summarize(scores[f"{m} | {v[0]}"])["mean"] - summarize(reference)["mean"] for v in singles}
        worst = min(each, key=each.get)
        print(f"  {m:17} none lost {gap(scores[f'{m} | none lost'], reference)}"
              f" | any one lost, average {gap(average, reference)}"
              f" | worst {worst} {each[worst]:+.1%}")
        print(f"  {'':17} C3 {gap(scores[f'{m} | C3'], reference)} | C4 {gap(scores[f'{m} | C4'], reference)}"
              f" | C3+C4 {gap(scores[f'{m} | C3+C4'], reference)}")
    print(f"\nCSP + LDA, standard on clean: {summarize(csp_reference)['mean']:.1%}")
    for m in ("standard", "reduced"):
        print(f"  {m:17} C3 {gap(csp_scores[f'{m} | C3'], csp_reference)} | C4 {gap(csp_scores[f'{m} | C4'], csp_reference)}"
              f" | C3+C4 {gap(csp_scores[f'{m} | C3+C4'], csp_reference)}")

    output = Path("results/missing_channels.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps({"gradient boosting": scores, "CSP + LDA": csp_scores}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
