import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import FactorAnalysis
from sklearn.model_selection import cross_val_score

from neuromirror.encoding import FEATURE_SETS, EncodingModel, bits_per_spike, kinematic_features, pooled
from neuromirror.kinematics import WienerFilter, r2
from neuromirror.session import open_session
from neuromirror.spikes import bin_counts

PATH = Path("data/raw/dandi/000129/sub-Indy_desc-train_behavior+ecephys.nwb")
WIDTH_MS = 20
LAGS = range(0, 16)
FACTORS = (0, 1, 2, 4, 8, 16)
POOL = 5
SEEDS = 5


def bin_means(x, width):
    n = len(x) // width
    return x[: n * width].reshape(n, width, -1).mean(axis=1)


def load(path=PATH):
    with open_session(path) as session:
        ticks, units = session.spikes.merged()
        per_bin = int(round(WIDTH_MS / 1000 / float(session.spikes.resolution)))
        velocity = bin_means(session.signals["finger_vel"].read(), WIDTH_MS)
        position = bin_means(session.signals["finger_pos"].read()[:, :2], WIDTH_MS)
        n = len(velocity)
        counts = bin_counts(ticks, units, len(session.spikes.units), per_bin, 0, n * per_bin)
        trials = session.trials
        chunk = (np.arange(n) * WIDTH_MS / 1000 / (trials["stop_time"][0] - trials["start_time"][0])).astype(int)
        split = np.where(chunk < len(trials["split"]), trials["split"][np.minimum(chunk, len(trials["split"]) - 1)], "")
    return counts, velocity, position, split


def shifted(x, lag):
    return np.vstack([x[lag:], np.full((lag, x.shape[1]), np.nan)]) if lag else x


def runs(split, valid, which):
    keep = (split == which) & valid
    edges = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(int), [0]])))
    return [slice(a, b) for a, b in zip(edges[::2], edges[1::2])]


def design(velocity, position, names, lag):
    features = kinematic_features(shifted(velocity, lag), shifted(position, lag), names)
    return features, np.isfinite(features).all(axis=1) & np.isfinite(velocity).all(axis=1)


def fit_model(counts, features, train, factors=0):
    return EncodingModel(factors=factors, pool=POOL).fit([counts[r] for r in train], [features[r] for r in train])


def score(model, counts, features, chosen, null):
    y = np.vstack([counts[r] for r in chosen])
    rates = np.vstack([model.rates(features[r]) for r in chosen])
    per_unit = np.array([bits_per_spike(y[:, [i]], rates[:, [i]], null[[i]]) if y[:, i].sum() else 0.0
                         for i in range(y.shape[1])])
    return {"bits per spike": float(bits_per_spike(y, rates, null)),
            "median unit": float(np.median(per_unit)), "units above 0.05": int((per_unit > 0.05).sum())}


def residual_windows(model, counts, features, chosen):
    return np.vstack([pooled(counts[r] - model.rates(features[r]), POOL) for r in chosen])


def raw_windows(counts, chosen):
    return np.vstack([pooled(counts[r], POOL) for r in chosen])


def off_diagonal(m):
    return m[np.triu_indices(len(m), 1)]


def statistics(model, real, simulated, features, chosen, active):
    out = {}
    real_mean = np.vstack([real[r] for r in chosen]).mean(axis=0)[active]
    sim_mean = np.vstack([simulated[r] for r in chosen]).mean(axis=0)[active]
    out["mean rate ratio, median"] = float(np.median(sim_mean / real_mean))
    out["mean rate correlation"] = float(np.corrcoef(real_mean, sim_mean)[0, 1])
    fano = lambda w: np.median(w.var(axis=0)[active] / w.mean(axis=0)[active])
    out["Fano factor, real"] = float(fano(raw_windows(real, chosen)))
    out["Fano factor, simulated"] = float(fano(raw_windows(simulated, chosen)))
    real_corr = np.corrcoef(residual_windows(model, real, features, chosen)[:, active].T)
    sim_corr = np.corrcoef(residual_windows(model, simulated, features, chosen)[:, active].T)
    out["noise correlation, real mean"] = float(off_diagonal(real_corr).mean())
    out["noise correlation, simulated mean"] = float(off_diagonal(sim_corr).mean())
    out["noise correlation pattern match"] = float(np.corrcoef(off_diagonal(real_corr), off_diagonal(sim_corr))[0, 1])
    return out


def split_half(model, counts, features, chosen, active):
    half = len(chosen) // 2
    a = np.corrcoef(residual_windows(model, counts, features, chosen[:half])[:, active].T)
    b = np.corrcoef(residual_windows(model, counts, features, chosen[half:])[:, active].T)
    return float(np.corrcoef(off_diagonal(a), off_diagonal(b))[0, 1])


def simulate_runs(model, features, chosen, n, units, seed, shared=True):
    out = np.zeros((n, units), dtype=np.int64)
    rng = np.random.default_rng(seed)
    for r in chosen:
        out[r] = model.simulate(features[r], rng, shared=shared)
    return out


def decode(train_counts, test_counts, velocity, train, test):
    model = WienerFilter(history=10, alpha=10.0).fit([train_counts[r] for r in train], [velocity[r] for r in train])
    truth = np.vstack([velocity[r] for r in test])
    return float(r2(truth, np.vstack([model.predict(test_counts[r]) for r in test])))


def main():
    counts, velocity, position, split = load()
    n, units = counts.shape
    velocity_cm = velocity * 100
    results = {"bins": n, "units": units, "bin ms": WIDTH_MS,
               "still fraction": float(np.nanmean(np.hypot(*velocity.T) < 0.01))}

    sweep = {}
    for lag in LAGS:
        features, valid = design(velocity, position, FEATURE_SETS["velocity + speed"], lag)
        train = runs(split, valid, "train")
        null = np.vstack([counts[r] for r in train]).mean(axis=0)
        sweep[lag * WIDTH_MS] = score(fit_model(counts, features, train), counts, features, train, null)["bits per spike"]
    best_lag = max(sweep, key=sweep.get) // WIDTH_MS
    results["lag sweep, train bits per spike"] = sweep
    results["lag ms"] = best_lag * WIDTH_MS
    print("lag sweep", {k: round(v, 4) for k, v in sweep.items()}, "best", best_lag * WIDTH_MS, "ms", flush=True)

    _, valid = design(velocity, position, FEATURE_SETS["velocity + speed + position"], best_lag)
    train, val = runs(split, valid, "train"), runs(split, valid, "val")
    null = np.vstack([counts[r] for r in train]).mean(axis=0)
    active = np.vstack([counts[r] for r in val]).sum(axis=0) >= 50
    results["units with 50+ val spikes"] = int(active.sum())

    results["feature sets, val"] = {}
    for label, names in FEATURE_SETS.items():
        features, _ = design(velocity, position, names, best_lag)
        results["feature sets, val"][label] = score(fit_model(counts, features, train), counts, features, val, null)
        print(label, results["feature sets, val"][label], flush=True)

    names = FEATURE_SETS["velocity + speed + position"]
    features, _ = design(velocity, position, names, best_lag)
    base = fit_model(counts, features, train)
    reliable = np.vstack([counts[r] for r in train]).mean(axis=0) >= base.min_rate
    results["units with shared noise (1 Hz or more)"] = int(reliable.sum())
    windows = (residual_windows(base, counts, features, train) / np.sqrt(
        np.maximum(np.vstack([pooled(base.rates(features[r]), POOL) for r in train]), 1e-9)))[:, reliable]
    results["factor cross-validation, train"] = {
        k: float(np.mean(cross_val_score(FactorAnalysis(k, random_state=0), windows, cv=5))) for k in FACTORS if k}
    factors = max(results["factor cross-validation, train"], key=results["factor cross-validation, train"].get)
    results["factors chosen"] = factors
    print("factor cv", results["factor cross-validation, train"], "chosen", factors, flush=True)

    half = split_half(base, counts, features, val, active)
    results["noise pattern, real split-half"] = half
    results["noise pattern, best possible match"] = float(np.sqrt(2 * half / (1 + half)))
    print("noise pattern split-half", round(half, 3), "best possible", round(np.sqrt(2 * half / (1 + half)), 3))

    everything = train + val
    results["Wiener decoding R2 real -> real, val"] = decode(counts, counts, velocity_cm, train, val)
    results["simulated vs real, val"] = {}
    for k in FACTORS:
        model = fit_model(counts, features, train, k)
        stats, decoding = [], {"sim -> sim": [], "sim -> real": [], "real -> sim": []}
        for seed in range(SEEDS):
            sim = simulate_runs(model, features, everything, n, units, seed)
            stats.append(statistics(base, counts, sim, features, val, active))
            decoding["sim -> sim"].append(decode(sim, sim, velocity_cm, train, val))
            decoding["sim -> real"].append(decode(sim, counts, velocity_cm, train, val))
            decoding["real -> sim"].append(decode(counts, sim, velocity_cm, train, val))
        row = {key: float(np.mean([s[key] for s in stats])) for key in stats[0]}
        row.update({f"Wiener R2 {key}": float(np.mean(v)) for key, v in decoding.items()})
        row["Wiener R2 sim -> sim, seed sd"] = float(np.std(decoding["sim -> sim"]))
        row["timescale ms"] = [float(-WIDTH_MS / np.log(p)) for p in model.persistence]
        results["simulated vs real, val"][f"{k} shared factors"] = row
        print(k, {key: round(v, 3) if isinstance(v, float) else [round(t) for t in v] for key, v in row.items()},
              flush=True)

    Path("results").mkdir(exist_ok=True)
    Path("results/encoding_model.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
