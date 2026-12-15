import numpy as np
from mne.decoding import CSP
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline


def gradient_boosting(k=10):
    return make_pipeline(
        SelectKBest(f_classif, k=k),
        HistGradientBoostingClassifier(min_samples_leaf=5, random_state=0),
    )


def csp_lda(components=6):
    return make_pipeline(
        CSP(n_components=components, reg="ledoit_wolf", log=True), LinearDiscriminantAnalysis()
    )


def across_subjects(model, X, y, subjects, folds=10):
    scores = {}
    for train, test in GroupKFold(folds).split(X, y, subjects):
        model.fit(X[train], y[train])
        predictions = model.predict(X[test])
        for subject in np.unique(subjects[test]):
            mask = subjects[test] == subject
            scores[int(subject)] = float(np.mean(predictions[mask] == y[test][mask]))
    return scores


def within_subjects(model, X, y, subjects, folds=5):
    scores = {}
    for subject in np.unique(subjects):
        mask = subjects == subject
        splitter = StratifiedKFold(folds, shuffle=True, random_state=0)
        scores[int(subject)] = float(
            cross_val_score(model, X[mask], y[mask], cv=splitter).mean()
        )
    return scores


def summarize(scores):
    values = np.array(list(scores.values()))
    low = high = values.mean()
    if len(values) > 1 and values.std() > 0:
        low, high = stats.t.interval(
            0.95, len(values) - 1, loc=values.mean(), scale=stats.sem(values)
        )
    return {
        "subjects": len(values),
        "mean": float(values.mean()),
        "ci95": (float(low), float(high)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def across_subjects_by_position(model, windows, y, subjects, folds=10):
    scores = [{} for _ in windows]
    for train, test in GroupKFold(folds).split(windows[0], y, subjects):
        model.fit(
            np.concatenate([w[train] for w in windows]),
            np.tile(y[train], len(windows)),
        )
        for position, w in enumerate(windows):
            predictions = model.predict(w[test])
            for subject in np.unique(subjects[test]):
                mask = subjects[test] == subject
                scores[position][int(subject)] = float(
                    np.mean(predictions[mask] == y[test][mask])
                )
    return scores


def across_subjects_predictions(model, X, y, subjects, prepare=None, folds=10):
    predictions = np.empty_like(y)
    for train, test in GroupKFold(folds).split(X, y, subjects):
        data = X if prepare is None else prepare(X, train)
        model.fit(data[train], y[train])
        predictions[test] = model.predict(data[test])
    return predictions


def subject_scores(predictions, y, subjects, mask=None):
    keep = np.ones(len(y), bool) if mask is None else mask
    return {
        int(s): float(np.mean(predictions[keep & (subjects == s)] == y[keep & (subjects == s)]))
        for s in np.unique(subjects[keep])
    }
