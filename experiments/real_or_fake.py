import json
import sys
import time
from pathlib import Path

import numpy as np

from neuromirror import mc_rtt
from neuromirror.encoding import FEATURE_SETS, dead_time_from_intervals
from neuromirror.mc_rtt import intervals
from neuromirror.real_or_fake import CONTEXT_TYPES, detect, importance, window_features, windows
from neuromirror.session import open_session

BLOCKS = 5
WINDOW_BINS = 50
SHORT_WINDOW_BINS = 30
SEEDS = 5
DT = mc_rtt.WIDTH_MS / 1000
SWEEP_MS = (0, 2, 4, 6, 8, 10, 12)
SWEEP_SEEDS = 2
FULL = "velocity + speed + position"
STEP21_LAG = 8
VARIANTS = {
    "no dead time": {"features": FULL, "factors": mc_rtt.FACTORS, "cap": True, "dead": False, "lag": STEP21_LAG},
    "no shared factors": {"features": FULL, "factors": 0, "cap": True, "dead": False, "lag": STEP21_LAG},
    "no cap on spikes per bin": {"features": FULL, "factors": mc_rtt.FACTORS, "cap": False, "dead": False,
                                 "lag": STEP21_LAG},
    "velocity tuning only": {"features": "velocity", "factors": mc_rtt.FACTORS, "cap": True, "dead": False,
                             "lag": STEP21_LAG},
    "with a dead time": {"features": FULL, "factors": mc_rtt.FACTORS, "cap": True, "dead": True, "lag": STEP21_LAG},
    "dead time and compressed speed": {"features": FULL, "factors": mc_rtt.FACTORS, "cap": True, "dead": True,
                                       "lag": mc_rtt.LAG_BINS, "compress": True},
}
EXPLAINED = ("no dead time", "with a dead time", "dead time and compressed speed")


def interval_facts(ticks, units, n_units, resolution, duration):
    rows = {}
    for lo, hi in ((0, 2), (2, 5), (5, 10)):
        observed = expected = 0.0
        for u in range(n_units):
            t = np.sort(ticks[units == u]) * resolution
            rate = len(t) / duration
            if len(t) < 2 or rate < 5:
                continue
            isi = np.diff(t)
            observed += np.sum((isi >= lo / 1000) & (isi < hi / 1000))
            expected += (np.exp(-rate * lo / 1000) - np.exp(-rate * hi / 1000)) * len(isi)
        rows[f"{lo}-{hi} ms"] = {"observed": int(observed), "Poisson at the unit's rate": float(expected)}
    shortest = np.array([np.diff(np.sort(ticks[units == u])).min() * resolution * 1000
                         for u in range(n_units) if (units == u).sum() > 1])
    return {"short intervals, units 5+ Hz": rows,
            "shortest interval per unit, ms": {"min": float(shortest.min()), "median": float(np.median(shortest)),
                                               "max": float(shortest.max())}}


def fit(counts, designs, train, variant, tau):
    compress = mc_rtt.SPEED_SCALE if variant.get("compress") else 0.0
    model = mc_rtt.fit_model(counts, designs[key(variant)], train, variant["factors"],
                             FEATURE_SETS[variant["features"]], compress)
    if not variant["cap"]:
        model.ceiling = np.full_like(model.ceiling, np.iinfo(np.int64).max)
    if variant["dead"]:
        model.dead_bins = tau / DT
    return model


def key(variant):
    return variant["features"], variant["lag"]


def simulate(model, features, held, shape, seed, k):
    rng = np.random.default_rng([seed, k])
    out = np.zeros(shape, dtype=np.int64)
    for r in held:
        out[r] = model.simulate(features[r], rng)
    return out


def cut(x, chosen):
    return np.stack([x[w] for w in chosen])


def summary(aucs):
    return {"mean": float(np.mean(aucs)), "lowest": float(np.min(aucs)), "highest": float(np.max(aucs)),
            "per seed": [float(a) for a in aucs]}


def explain(X_real, X_fake, labels, groups, top=10):
    result = detect(X_real, X_fake, groups)
    kinds = list(dict.fromkeys(kind for kind, _ in labels))
    by_type = {}
    for kind in kinds:
        cols = [i for i, label in enumerate(labels) if label[0] == kind]
        by_type[kind] = {"alone": detect(X_real[:, cols], X_fake[:, cols], groups)["auc"],
                         "drop when shuffled": importance(result, cols)}
    drops = np.array([importance(result, [i], repeats=5, seed=i) for i in range(len(labels))])
    best = np.argsort(-drops)[:top]
    features = [{"type": labels[i][0], "unit": labels[i][1], "drop when shuffled": float(drops[i]),
                 "real median": float(np.nanmedian(X_real[:, i])), "fake median": float(np.nanmedian(X_fake[:, i]))}
                for i in best]
    return {"auc": result["auc"], "feature types": by_type, "top features": features}


def main():
    started = time.perf_counter()
    counts, velocity, position, split = mc_rtt.load()
    with open_session(mc_rtt.PATH) as session:
        ticks, units = session.spikes.merged()
        names = list(session.spikes.units)
        resolution = float(session.spikes.resolution)
    n, n_units = counts.shape
    per_bin = int(round(DT / resolution))
    lags = sorted({v["lag"] for v in VARIANTS.values()})
    designs = {(name, lag): mc_rtt.design(velocity, position, FEATURE_SETS[name], lag)[0]
               for name in (FULL, "velocity") for lag in lags}
    valid = np.logical_and.reduce([mc_rtt.design(velocity, position, FEATURE_SETS[FULL], lag)[1] for lag in lags])
    block = (np.arange(n) * BLOCKS // n).astype(str)
    held = {k: mc_rtt.runs(block, valid, str(k)) for k in range(BLOCKS)}
    train = {k: [r for j in range(BLOCKS) if j != k for r in held[j]] for k in range(BLOCKS)}
    taus = {k: dead_time_from_intervals(intervals(ticks, units, n_units, per_bin, block != str(k), resolution))
            for k in range(BLOCKS)}
    results = {"blocks": BLOCKS, "window s": WINDOW_BINS * DT, "seeds": SEEDS, "units": n_units,
               "spike intervals": interval_facts(ticks, units, n_units, resolution, n * DT),
               "dead time ms, all data": dead_time_from_intervals(
                   intervals(ticks, units, n_units, per_bin, np.ones(n, dtype=bool), resolution)) * 1000,
               "dead time ms, from each fold's training blocks": [taus[k] * 1000 for k in range(BLOCKS)]}
    print("dead time", round(results["dead time ms, all data"], 2), "ms; per fold",
          [round(t * 1000, 2) for t in taus.values()], flush=True)

    chosen = {k: windows(held[k], WINDOW_BINS) for k in range(BLOCKS)}
    groups = np.concatenate([[k] * len(chosen[k]) for k in range(BLOCKS)])
    real = np.concatenate([cut(counts, chosen[k]) for k in range(BLOCKS)])
    results["windows per class"] = int(len(real))

    results["variants"] = {}
    kept = {}
    for name, variant in VARIANTS.items():
        seeds = range(2 * SEEDS) if name == "no dead time" else range(SEEDS)
        fakes, expected, drift, ratio = {s: [] for s in seeds}, [], [], []
        for k in range(BLOCKS):
            model = fit(counts, designs, train[k], variant, taus[k])
            features = designs[key(variant)]
            rates = np.zeros(counts.shape)
            for r in held[k]:
                rates[r] = model.rates(features[r])
            expected.append(cut(rates, chosen[k]))
            for s in seeds:
                fakes[s].append(cut(simulate(model, features, held[k], counts.shape, s, k), chosen[k]))
            rows = np.concatenate([np.arange(r.start, r.stop) for r in held[k]])
            busy = counts[rows].mean(axis=0) / DT >= 1
            drift.append(float(np.median(np.abs(np.log(counts[rows].mean(axis=0)[busy] / rates[rows].mean(axis=0)[busy])))))
            ratio.append(float(fakes[0][-1].mean() / cut(counts, chosen[k]).mean()))
        expected = np.concatenate(expected)
        X_real, labels = window_features(real, names, DT, expected)
        spikes_only = [i for i, label in enumerate(labels) if label[0] not in CONTEXT_TYPES
                       and label[0] != "population distance from prediction"]
        X_fake = {s: window_features(np.concatenate(v), names, DT, expected)[0] for s, v in fakes.items()}
        row = {"spikes only": summary([detect(X_real[:, spikes_only], X_fake[s][:, spikes_only], groups)["auc"]
                                       for s in range(SEEDS)]),
               "given the movement": summary([detect(X_real, X_fake[s], groups)["auc"] for s in range(SEEDS)]),
               "real rate vs predicted, median |log ratio| per block": drift,
               "mean count fake / real per block, seed 0": ratio}
        if name == "no dead time":
            row["fake vs fake, spikes only"] = summary(
                [detect(X_fake[s][:, spikes_only], X_fake[s + SEEDS][:, spikes_only], groups)["auc"]
                 for s in range(SEEDS)])
            row["fake vs fake, given the movement"] = summary(
                [detect(X_fake[s], X_fake[s + SEEDS], groups)["auc"] for s in range(SEEDS)])
        if name in EXPLAINED:
            kept[name] = (X_real, X_fake[0], labels, spikes_only)
        results["variants"][name] = row
        print(name, {k: round(v["mean"], 3) for k, v in row.items() if isinstance(v, dict)},
              f"({time.perf_counter() - started:.0f} s)", flush=True)

    results["what gives it away"] = {}
    for name, (X_real, X_fake, labels, spikes_only) in kept.items():
        results["what gives it away"][name] = {
            "spikes only": explain(X_real[:, spikes_only], X_fake[:, spikes_only],
                                   [labels[i] for i in spikes_only], groups),
            "given the movement": explain(X_real, X_fake, labels, groups)}
        print("explained", name, f"({time.perf_counter() - started:.0f} s)", flush=True)

    sweep = {}
    variant = VARIANTS["with a dead time"]
    X_real, _ = window_features(real, names, DT)
    for ms in SWEEP_MS:
        aucs = []
        fakes = {s: [] for s in range(SWEEP_SEEDS)}
        for k in range(BLOCKS):
            model = fit(counts, designs, train[k], variant, ms / 1000)
            for s in range(SWEEP_SEEDS):
                fakes[s].append(cut(simulate(model, designs[key(variant)], held[k], counts.shape, s, k), chosen[k]))
        for s in range(SWEEP_SEEDS):
            aucs.append(detect(X_real, window_features(np.concatenate(fakes[s]), names, DT)[0], groups)["auc"])
        sweep[ms] = summary(aucs)
        print("dead time", ms, "ms: AUC", round(sweep[ms]["mean"], 3), flush=True)
    results["dead time sweep, spikes only"] = sweep

    cross = {}
    short = {k: windows(held[k], SHORT_WINDOW_BINS) for k in range(BLOCKS)}
    short_groups = np.concatenate([[k] * len(short[k]) for k in range(BLOCKS)])
    X_short_real, _ = window_features(np.concatenate([cut(counts, short[k]) for k in range(BLOCKS)]), names, DT)
    nlb_train, nlb_val = mc_rtt.runs(split, valid, "train"), mc_rtt.runs(split, valid, "val")
    val_windows = windows(nlb_val, SHORT_WINDOW_BINS)
    val_groups = np.array([w.start * BLOCKS // n for w in val_windows])
    X_val_real, _ = window_features(cut(counts, val_windows), names, DT)
    tau_train = dead_time_from_intervals(intervals(ticks, units, n_units, per_bin, split == "train", resolution))
    for name in EXPLAINED:
        variant = VARIANTS[name]
        fakes = {s: [] for s in range(SEEDS)}
        for k in range(BLOCKS):
            model = fit(counts, designs, train[k], variant, taus[k])
            for s in range(SEEDS):
                fakes[s].append(cut(simulate(model, designs[key(variant)], held[k], counts.shape, s, k), short[k]))
        crossfit = [detect(X_short_real, window_features(np.concatenate(fakes[s]), names, DT)[0], short_groups)["auc"]
                    for s in range(SEEDS)]
        model = fit(counts, designs, nlb_train, variant, tau_train)
        shipped = [detect(X_val_real, window_features(cut(simulate(model, designs[key(variant)], nlb_val, counts.shape, s, 0),
                                                          val_windows), names, DT)[0], val_groups)["auc"]
                   for s in range(SEEDS)]
        cross[name] = {"cross-fitted, all data": summary(crossfit), "fit on NLB train, tested on NLB val": summary(shipped)}
        print("0.6 s windows", name, {k: round(v["mean"], 3) for k, v in cross[name].items()}, flush=True)
    results["0.6 s windows"] = {"windows per class, cross-fitted": int(len(X_short_real)),
                                "windows per class, val": int(len(X_val_real)),
                                "dead time ms, from NLB train": tau_train * 1000, **cross}
    results["seconds"] = time.perf_counter() - started

    Path("results").mkdir(exist_ok=True)
    Path("results/real_or_fake.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
