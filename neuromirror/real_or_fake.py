import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

BANDS = {"1-4 Hz": (1.0, 4.0), "4-8 Hz": (4.0, 8.0), "8-13 Hz": (8.0, 13.0), "13-25 Hz": (13.0, np.inf)}
UNIT_TYPES = ("spikes", "Fano factor", "most in a bin", "lag-1 autocorrelation")
CONTEXT_TYPES = ("distance from prediction", "follows prediction")


def windows(runs, length):
    return [slice(s, s + length) for r in runs for s in range(r.start, r.stop - length + 1, length)]


def _ratio(num, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def _correlation(a, b):
    a, b = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
    return _ratio((a * b).sum(axis=1), np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1)))


def _pairwise(window):
    active = window.var(axis=0) > 0
    if active.sum() < 2:
        return np.nan
    c = np.corrcoef(window[:, active].T)
    return float(c[np.triu_indices(len(c), 1)].mean())


def _band_power(population, dt):
    x = population - population.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(x, axis=1)) ** 2
    freqs = np.fft.rfftfreq(population.shape[1], dt)
    total = power[:, freqs > 0].sum(axis=1)
    return {name: _ratio(power[:, (freqs >= lo) & (freqs < hi)].sum(axis=1), total)
            for name, (lo, hi) in BANDS.items()}


def window_features(counts, units, dt, expected=None):
    c = np.asarray(counts, dtype=float)
    mean = c.mean(axis=1)
    x = c - mean[:, None, :]
    columns = {
        "spikes": c.sum(axis=1),
        "Fano factor": _ratio(c.var(axis=1), mean),
        "most in a bin": c.max(axis=1),
        "lag-1 autocorrelation": _ratio((x[:, :-1] * x[:, 1:]).sum(axis=1), (x**2).sum(axis=1)),
    }
    if expected is not None:
        e = np.asarray(expected, dtype=float)
        columns["distance from prediction"] = _ratio(c.sum(axis=1) - e.sum(axis=1), np.sqrt(e.sum(axis=1)))
        columns["follows prediction"] = np.stack([_correlation(c[:, :, i], e[:, :, i]) for i in range(c.shape[2])], 1)
    blocks, labels = [], []
    for kind, values in columns.items():
        blocks.append(values)
        labels += [(kind, str(u)) for u in units]
    population = c.sum(axis=2)
    pop = {"population spikes": population.sum(axis=1),
           "population Fano factor": _ratio(population.var(axis=1), population.mean(axis=1)),
           "pairwise correlation": np.array([_pairwise(w) for w in c])}
    pop.update({f"power {name}": v for name, v in _band_power(population, dt).items()})
    if expected is not None:
        e_pop = np.asarray(expected, dtype=float).sum(axis=2)
        pop["population distance from prediction"] = _ratio(population.sum(axis=1) - e_pop.sum(axis=1),
                                                            np.sqrt(e_pop.sum(axis=1)))
    for kind, values in pop.items():
        blocks.append(values[:, None])
        labels.append((kind, "population"))
    return np.hstack(blocks), labels


def classifier(seed=0):
    return HistGradientBoostingClassifier(random_state=seed)


def _stack(real, fake, groups):
    X = np.vstack([real, fake])
    y = np.concatenate([np.ones(len(real), dtype=int), np.zeros(len(fake), dtype=int)])
    return X, y, np.concatenate([groups, groups])


def detect(real, fake, groups, seed=0):
    X, y, g = _stack(real, fake, np.asarray(groups))
    folds = []
    for held in np.unique(g):
        test = g == held
        model = classifier(seed).fit(X[~test], y[~test])
        folds.append({"group": held, "model": model, "X": X[test], "y": y[test],
                      "auc": float(roc_auc_score(y[test], model.predict_proba(X[test])[:, 1]))})
    return {"auc": float(np.mean([f["auc"] for f in folds])), "folds": folds}


def importance(result, columns, repeats=5, seed=0):
    rng = np.random.default_rng(seed)
    drops = []
    for f in result["folds"]:
        for _ in range(repeats):
            X = f["X"].copy()
            X[:, columns] = X[rng.permutation(len(X))][:, columns]
            drops.append(f["auc"] - roc_auc_score(f["y"], f["model"].predict_proba(X)[:, 1]))
    return float(np.mean(drops))
