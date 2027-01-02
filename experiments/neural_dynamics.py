import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import FactorAnalysis

sys.path.insert(0, str(Path(__file__).parent))
from real_or_fake import BLOCKS, DT, SEEDS, WINDOW_BINS, cut, summary  # noqa: E402

from neuromirror import mc_rtt  # noqa: E402
from neuromirror.encoding import FEATURE_SETS, bits_per_spike, dead_time_from_intervals, pooled  # noqa: E402
from neuromirror.kinematics import WienerFilter, r2  # noqa: E402
from neuromirror.real_or_fake import CONTEXT_TYPES, detect, window_features, windows  # noqa: E402
from neuromirror.session import open_session  # noqa: E402
from neuromirror.tasks import target_changes  # noqa: E402

NAMES = FEATURE_SETS["velocity + speed + position"]
LAGS = (4, 5, 6, 7, 8)
MEMORIES = ((), (100,), (300,), (40, 120), (50, 150), (80, 250), (50, 500), (50, 150, 500), (100, 300, 1000),
            (40, 100, 250, 600))
NOISE_FACTORS = (4, 8, 16)
DIRECTIONS = 8
AROUND = np.arange(-8, 16)
ONSET_SPEED = 0.05
PLANES = 6
FAKES = 10
RESAMPLES = 200
MODELS = {"tuning only": (), "with movement memory": mc_rtt.MEMORY_MS}


def stack(x, chosen):
    return np.vstack([x[r] for r in chosen])


class Predictor:
    def __init__(self, model, features, valid):
        self.model, self.features, self.valid = model, features, valid

    def led(self, chosen):
        return mc_rtt.with_lead(chosen, self.valid) if self.model.memory else (chosen, [0] * len(chosen))

    def rates(self, chosen):
        out = np.full((len(self.features), self.model.weights.shape[1]), np.nan)
        for r, wide, lead in zip(chosen, *self.led(chosen)):
            out[r] = self.model.rates(self.features[wide])[lead:]
        return out

    def simulate(self, chosen, rng, shared=True):
        out = np.zeros((len(self.features), self.model.weights.shape[1]), dtype=np.int64)
        for r, wide, lead in zip(chosen, *self.led(chosen)):
            out[r] = self.model.simulate(self.features[wide], rng, shared)[lead:]
        return out


def fitted(counts, features, valid, train, memory_ms, factors=0):
    return Predictor(mc_rtt.fit_model(counts, features, train, factors, NAMES, mc_rtt.SPEED_SCALE, memory_ms, valid),
                     features, valid)


def choose(counts, velocity, position, split):
    steps = np.flatnonzero(split == "train")
    inner = np.where(split == "train", np.where(np.arange(len(split)) < steps[int(0.75 * len(steps))], "fit", "check"), "")
    grid = {}
    for lag in LAGS:
        features, valid = mc_rtt.design(velocity, position, NAMES, lag)
        fit, check = mc_rtt.runs(inner, valid, "fit"), mc_rtt.runs(inner, valid, "check")
        null = stack(counts, fit).mean(axis=0)
        for memory in MEMORIES:
            rates = fitted(counts, features, valid, fit, memory).rates(check)
            grid[f"{lag * mc_rtt.WIDTH_MS} ms, memory {list(memory)}"] = bits_per_spike(
                stack(counts, check), stack(rates, check), null)
    best = max(grid, key=grid.get)
    print("chosen on train:", best, round(grid[best], 4), flush=True)
    return grid, best


def log_likelihood(y, C, psi, A, Q):
    z, P, total = np.zeros(len(A)), np.eye(len(A)), 0.0
    G, constant = (C.T / psi) @ C, np.log(psi).sum() + len(psi) * np.log(2 * np.pi)
    for row in y:
        information = np.linalg.inv(P) + G
        V, error = np.linalg.inv(information), row - C @ z
        q = (C.T / psi) @ error
        total -= 0.5 * ((error**2 / psi).sum() - q @ V @ q + constant + np.linalg.slogdet(P)[1]
                        + np.linalg.slogdet(information)[1])
        z, P = A @ (z + V @ q), A @ V @ A.T + Q
    return total


def stable(A, largest=0.97):
    return A * min(1.0, largest / np.abs(np.linalg.eigvals(A)).max())


def shared_noise(counts, rates, train, held, d):
    busy = stack(counts, train).mean(axis=0) >= 0.02
    long = lambda chosen: [r for r in chosen if r.stop - r.start >= 4 * mc_rtt.POOL]
    left = lambda chosen: [((pooled(counts[r] - rates[r], mc_rtt.POOL))
                            / np.sqrt(np.maximum(pooled(rates[r], mc_rtt.POOL), 1e-9)))[:, busy] for r in long(chosen)]
    seen, new = left(train), left(held)
    fa = FactorAnalysis(d, random_state=0).fit(np.vstack(seen))
    C, psi = fa.components_.T, fa.noise_variance_
    readout = fa.transform(np.eye(len(psi)) + fa.mean_).T
    undo = np.linalg.inv(readout @ C)
    zs = [fa.transform(s) for s in seen]
    lagged = [sum(z[k:].T @ z[:-k] for z in zs) / sum(len(z) - k for z in zs) for k in (1, 2)]
    coupled = undo @ lagged[0] @ undo.T
    choices = {"no carry-over": np.zeros((d, d)),
               "each factor on its own": np.diag(np.clip(np.diag(lagged[1]) / np.diag(lagged[0]), 1e-3, 0.999)),
               "factors drive each other": stable(coupled),
               "factors drive each other, no turning": stable((coupled + coupled.T) / 2)}
    out, windows_seen = {}, sum(len(y) for y in new)
    for name, A in choices.items():
        w, V = np.linalg.eigh(np.eye(d) - A @ A.T)
        Q = V @ np.diag(np.maximum(w, 1e-4)) @ V.T
        out[name] = sum(log_likelihood(y - fa.mean_, C, psi, A, Q) for y in new) / windows_seen
    return out


def reaches(velocity, position, target):
    speed, n = np.hypot(*velocity.T), len(velocity)
    starts = list(target_changes(target))
    onsets, angles = [], []
    for a, b in zip(starts, starts[1:] + [n]):
        quick = [k for k in range(max(a, 1), b) if speed[k] > ONSET_SPEED >= speed[k - 1]]
        if not quick or quick[0] < 15 or quick[0] + 25 >= n:
            continue
        k = quick[0]
        d = position[k + 15] - position[k]
        if np.isfinite(velocity[k - 15 : k + 25]).all() and np.hypot(*d) >= 0.01:
            onsets.append(k)
            angles.append(np.arctan2(d[1], d[0]))
    way = ((np.array(angles) + np.pi) / (2 * np.pi) * DIRECTIONS).astype(int) % DIRECTIONS
    return np.array(onsets), way


def averages(spikes, onsets, way):
    smooth = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    out = np.array([np.nanmean([spikes[o + AROUND] for o in onsets[way == c]], axis=0) for c in range(DIRECTIONS)])
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, 2, mode="edge"), smooth, "valid"), 1, out)


def rotation(average):
    x = average / (average.max(axis=(0, 1)) - average.min(axis=(0, 1)) + 0.1)
    x = x - x.mean(axis=0, keepdims=True)
    flat = x.reshape(-1, x.shape[2])
    flat = flat - flat.mean(axis=0)
    directions = np.linalg.svd(flat, full_matrices=False)[2][:PLANES]
    z = (flat @ directions.T).reshape(DIRECTIONS, len(AROUND), PLANES)
    change = (np.diff(z, axis=1) / DT).reshape(-1, PLANES)
    middle = ((z[:, 1:] + z[:, :-1]) / 2).reshape(-1, PLANES)
    free = np.linalg.lstsq(middle, change, rcond=None)[0].T
    pairs = [(i, j) for i in range(PLANES) for j in range(i)]
    basis = np.zeros((len(pairs), PLANES, PLANES))
    for k, (i, j) in enumerate(pairs):
        basis[k, i, j], basis[k, j, i] = -1, 1
    columns = np.column_stack([(middle @ b.T).ravel() for b in basis])
    turning = np.tensordot(np.linalg.lstsq(columns, change.ravel(), rcond=None)[0], basis, 1)
    explained = lambda M: float(1 - ((change - middle @ M.T) ** 2).sum() / (change**2).sum())
    return {"any dynamics R2": explained(free), "rotation R2": explained(turning),
            "fastest turn Hz": float(np.abs(np.linalg.eigvals(turning).imag).max() / (2 * np.pi))}


def mean_of(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def main():
    began = time.perf_counter()
    counts, velocity, position, split = mc_rtt.load()
    n, n_units = counts.shape
    results = {"memory ms": list(mc_rtt.MEMORY_MS)}
    results["lag and memory, bits per spike"], results["chosen on train"] = choose(counts, velocity, position, split)

    features, valid = mc_rtt.design(velocity, position, NAMES, mc_rtt.LAG_BINS)
    train, val = mc_rtt.runs(split, valid, "train"), mc_rtt.runs(split, valid, "val")
    null = stack(counts, train).mean(axis=0)
    with open_session(mc_rtt.PATH) as session:
        ticks, units = session.spikes.merged()
        names, resolution = list(session.spikes.units), float(session.spikes.resolution)
        target = session.signals["target_pos"].read()[mc_rtt.WIDTH_MS - 1 :: mc_rtt.WIDTH_MS][:n]
    per_bin = int(round(DT / resolution))

    results["held out"], results["shared noise, held-out log-likelihood per 100 ms"] = {}, {}
    real_decoder = WienerFilter(history=10, alpha=10.0).fit([counts[r] for r in train], [velocity[r] for r in train])
    results["decoder fit on real spikes, R2 on val"] = {"real spikes": float(r2(
        stack(velocity, val), np.vstack([real_decoder.predict(counts[r]) for r in val])))}
    for label, memory in MODELS.items():
        p = fitted(counts, features, valid, train, memory, mc_rtt.FACTORS)
        p.model.dead_bins = mc_rtt.dead_time(mc_rtt.PATH, split == "train") / DT
        rates = p.rates(train + val)
        results["held out"][label] = bits_per_spike(stack(counts, val), stack(rates, val), null)
        results["shared noise, held-out log-likelihood per 100 ms"][label] = {
            str(d): shared_noise(counts, rates, train, val, d) for d in NOISE_FACTORS}
        fakes = [p.simulate(val, np.random.default_rng([7, s])) for s in range(SEEDS)]
        results["decoder fit on real spikes, R2 on val"][label] = summary([float(r2(
            stack(velocity, val), np.vstack([real_decoder.predict(f[r]) for r in val]))) for f in fakes])
        print(label, results["held out"][label], results["decoder fit on real spikes, R2 on val"][label]["mean"], flush=True)
        print(json.dumps(results["shared noise, held-out log-likelihood per 100 ms"][label]), flush=True)

    block = (np.arange(n) * BLOCKS // n).astype(str)
    held = {k: mc_rtt.runs(block, valid, str(k)) for k in range(BLOCKS)}
    others = {k: [r for j in range(BLOCKS) if j != k for r in held[j]] for k in range(BLOCKS)}
    dead = {k: dead_time_from_intervals(mc_rtt.intervals(ticks, units, n_units, per_bin, block != str(k), resolution))
            for k in range(BLOCKS)}
    chosen = {k: windows(held[k], WINDOW_BINS) for k in range(BLOCKS)}
    groups = np.concatenate([[k] * len(chosen[k]) for k in range(BLOCKS)])
    real = np.concatenate([cut(counts, chosen[k]) for k in range(BLOCKS)])
    onsets, way = reaches(velocity, position, target)
    results["reaches"] = len(onsets)
    spikes = counts.astype(float)
    found = {"real": rotation(averages(spikes, onsets, way))}
    rng = np.random.default_rng(0)
    draws = [rng.integers(len(onsets), size=len(onsets)) for _ in range(RESAMPLES)]
    resampled = {"real": [rotation(averages(spikes, onsets[d], way[d]))["rotation R2"] for d in draws]}
    found["real, directions shuffled"] = mean_of([rotation(averages(spikes, onsets, rng.permutation(way)))
                                                  for _ in range(FAKES)])
    results["real or fake"] = {}
    truth = averages(spikes, onsets, way)
    for label, memory in MODELS.items():
        fakes, rates = np.zeros((FAKES, n, n_units)), np.full(counts.shape, np.nan)
        for k in range(BLOCKS):
            p = fitted(counts, features, valid, others[k], memory, mc_rtt.FACTORS)
            p.model.dead_bins = dead[k] / DT
            rates = np.where(np.isfinite(rates), rates, p.rates(held[k]))
            for s in range(FAKES):
                fakes[s] += p.simulate(held[k], np.random.default_rng([s, k]))
        fakes[:, ~valid] = np.nan
        found[label] = mean_of([rotation(averages(f, onsets, way)) for f in fakes])
        found[label]["lowest and highest rotation R2"] = [f([rotation(averages(x, onsets, way))["rotation R2"]
                                                            for x in fakes]) for f in (min, max)]
        resampled[label] = [rotation(averages(fakes[i % FAKES], onsets[d], way[d]))["rotation R2"]
                            for i, d in enumerate(draws)]
        model = averages(rates, onsets, way)
        a, b = truth - truth.mean(axis=0), model - model.mean(axis=0)
        found[label]["share of the real average response explained"] = float(1 - ((a - b) ** 2).sum() / (a**2).sum())
        expected = np.concatenate([cut(rates, chosen[k]) for k in range(BLOCKS)])
        X, labels = window_features(real, names, DT, expected)
        alone = [i for i, (kind, _) in enumerate(labels)
                 if kind not in CONTEXT_TYPES and kind != "population distance from prediction"]
        aucs = {"spikes only": [], "given the movement": []}
        for s in range(SEEDS):
            fake = np.concatenate([cut(fakes[s], chosen[k]) for k in range(BLOCKS)])
            Y, _ = window_features(fake, names, DT, expected)
            aucs["spikes only"].append(detect(X[:, alone], Y[:, alone], groups)["auc"])
            aucs["given the movement"].append(detect(X, Y, groups)["auc"])
        results["real or fake"][label] = {k: summary(v) for k, v in aucs.items()}
        print(label, found[label], {k: round(np.mean(v), 3) for k, v in aucs.items()}, flush=True)
    results["rotation"] = found
    results["rotation R2, same resampled reaches, real minus model (5%, 50%, 95%)"] = {
        label: np.percentile(np.subtract(resampled["real"], resampled[label]), [5, 50, 95]).tolist() for label in MODELS}
    print(found["real"], found["real, directions shuffled"],
          results["rotation R2, same resampled reaches, real minus model (5%, 50%, 95%)"])
    results["minutes"] = (time.perf_counter() - began) / 60
    Path("results/neural_dynamics.json").write_text(json.dumps(results, indent=1))
    print(f"{results['minutes']:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
