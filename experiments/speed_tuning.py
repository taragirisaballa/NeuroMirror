import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import FactorAnalysis
from sklearn.model_selection import cross_val_score

sys.path.insert(0, str(Path(__file__).parent))
from encoding_model import decode, residual_windows, simulate_runs  # noqa: E402

from neuromirror import mc_rtt  # noqa: E402
from neuromirror.closed_loop import NAMES  # noqa: E402
from neuromirror.encoding import FEATURE_SETS, EncodingModel, bits_per_spike, kinematic_features, pooled  # noqa: E402
from neuromirror.kinematics import WienerFilter  # noqa: E402
from neuromirror.simulator import Calibration  # noqa: E402

STEP21_LAG = 8
LAGS = (4, 5, 6, 7, 8, 9)
SCALES = (0.0, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02)
OTHER_SHAPES = {"power": (0.05, 0.1, 0.2, 0.3, 0.5), "tanh": (0.03, 0.05, 0.1, 0.2, 0.3)}
EDGES = (0.0, 0.02, 0.1, 0.2, 0.3, 0.38, 0.44, 1.0)
FACTORS = (1, 2, 4, 8, 16)
SEEDS = 3
PROBE_SPEEDS = (0.05, 0.1, 0.2, 0.3, 0.44)


def squash(features, kind, scale):
    speed = np.hypot(features[:, 0], features[:, 1])
    shaped = {"power": lambda: speed ** scale, "tanh": lambda: scale * np.tanh(speed / scale)}[kind]()
    factor = np.divide(shaped, speed, out=np.ones_like(speed), where=speed > 0)
    out = features.copy()
    out[:, :2] *= factor[:, None]
    out[:, 2] = shaped
    return out


def binned(speed, values):
    return {f"{lo:.2f}-{hi:.2f} m/s": values((speed >= lo) & (speed < hi)) for lo, hi in zip(EDGES[:-1], EDGES[1:])}


def by_speed(counts, rates, speed):
    rest = speed < EDGES[1]
    return binned(speed, lambda m: {"bins": int(m.sum()),
                                    "real vs rest": float(counts[m].sum(1).mean() / counts[rest].sum(1).mean()),
                                    "model vs rest": float(rates[m].sum(1).mean() / rates[rest].sum(1).mean()),
                                    "model / real": float(rates[m].sum(1).mean() / counts[m].sum(1).mean())})


def gain_by_speed(encoder, decoder, speed, move=12, rest=30, repeats=12, seed=5):
    rng = np.random.default_rng(seed)
    intents, onsets = [], []
    for _ in range(repeats):
        for theta in rng.permutation(8) * np.pi / 4:
            d = np.array([np.cos(theta), np.sin(theta)])
            for sign in (1, -1):
                onsets.append((len(intents), sign * d))
                intents += [sign * speed * d] * move + [np.zeros(2)] * rest
    u = np.array(intents)
    position = np.array([0.0, 0.06]) + np.cumsum(u, axis=0) * 0.02
    live = encoder.live(np.random.default_rng(seed + 1))
    counts = np.array([live.step(kinematic_features(u[t][None], position[t][None], NAMES)[0]) for t in range(len(u))])
    v = decoder.predict(counts)
    return {axis: float(np.mean([v[s:s + move][:, k].mean() / (speed * d[k]) for s, d in onsets if abs(d[k]) > 0.99]))
            for k, axis in enumerate("xy")}


def still_jitter(encoder, decoder, seconds=60, seed=5):
    n = int(seconds / 0.02)
    u, position = np.zeros((n, 2)), np.tile([0.0, 0.06], (n, 1))
    live = encoder.live(np.random.default_rng(seed))
    counts = np.array([live.step(kinematic_features(u[t][None], position[t][None], NAMES)[0]) for t in range(n)])
    return float(np.hypot(*decoder.predict(counts)[50:].T).mean())


def main():
    counts, velocity, position, split = mc_rtt.load()
    names = FEATURE_SETS["velocity + speed + position"]
    stack = lambda x, chosen: np.vstack([x[r] for r in chosen])
    results = {"step 21 lag ms": STEP21_LAG * mc_rtt.WIDTH_MS}

    grid = {}
    for lag in LAGS:
        f, ok = mc_rtt.design(velocity, position, names, lag)
        train, val = mc_rtt.runs(split, ok, "train"), mc_rtt.runs(split, ok, "val")
        y_train, y_val = stack(counts, train), stack(counts, val)
        null = y_train.mean(axis=0)
        for scale in SCALES:
            model = EncodingModel(compress=scale, names=names).fit([counts[r] for r in train], [f[r] for r in train])
            grid[f"{lag * mc_rtt.WIDTH_MS} ms, {scale}"] = {
                "lag ms": lag * mc_rtt.WIDTH_MS, "scale m/s": scale,
                "train bits per spike": float(bits_per_spike(y_train, stack_rates(model, f, train), null)),
                "val bits per spike": float(bits_per_spike(y_val, stack_rates(model, f, val), null))}
        print(lag * mc_rtt.WIDTH_MS, "ms", {s: round(grid[f"{lag * mc_rtt.WIDTH_MS} ms, {s}"]["train bits per spike"], 4)
                                            for s in SCALES}, flush=True)
    results["lag and scale, bits per spike"] = grid
    best = max(grid.values(), key=lambda r: r["train bits per spike"])
    results["chosen on train"] = best
    assert (best["lag ms"], best["scale m/s"]) == (mc_rtt.LAG_BINS * mc_rtt.WIDTH_MS, mc_rtt.SPEED_SCALE), best

    features, valid = mc_rtt.design(velocity, position, names, mc_rtt.LAG_BINS)
    train, val = mc_rtt.runs(split, valid, "train"), mc_rtt.runs(split, valid, "val")
    y_train, y_val = stack(counts, train), stack(counts, val)
    null = y_train.mean(axis=0)
    speed_val = np.hypot(*stack(features, val)[:, :2].T)

    def held_out(feats, model):
        model.fit([counts[r] for r in train], [feats[r] for r in train])
        rates = stack_rates(model, feats, val)
        return {"val bits per spike": float(bits_per_spike(y_val, rates, null)),
                "firing by speed, val": by_speed(y_val, rates, speed_val)}

    shapes = {"none": held_out(features, EncodingModel()),
              f"log {mc_rtt.SPEED_SCALE}": held_out(features, EncodingModel(compress=mc_rtt.SPEED_SCALE, names=names))}
    for kind, scales in OTHER_SHAPES.items():
        for scale in scales:
            shapes[f"{kind} {scale}"] = held_out(squash(features, kind, scale), EncodingModel())
    results[f"shapes at {mc_rtt.LAG_BINS * mc_rtt.WIDTH_MS} ms"] = shapes
    print("shapes", {k: round(v["val bits per spike"], 4) for k, v in shapes.items()}, flush=True)

    sets = {}
    for label, set_names in FEATURE_SETS.items():
        f, _ = mc_rtt.design(velocity, position, set_names, mc_rtt.LAG_BINS)
        model = EncodingModel(compress=mc_rtt.SPEED_SCALE, names=set_names).fit([counts[r] for r in train], [f[r] for r in train])
        sets[label] = float(bits_per_spike(y_val, stack_rates(model, f, val), null))
    results["feature sets, val bits per spike"] = sets
    print("feature sets", {k: round(v, 4) for k, v in sets.items()}, flush=True)

    base = EncodingModel(compress=mc_rtt.SPEED_SCALE, names=names).fit([counts[r] for r in train], [features[r] for r in train])
    reliable = y_train.mean(axis=0) >= base.min_rate
    windows = (residual_windows(base, counts, features, train) / np.sqrt(
        np.maximum(np.vstack([pooled(base.rates(features[r]), mc_rtt.POOL) for r in train]), 1e-9)))[:, reliable]
    cv = {k: float(np.mean(cross_val_score(FactorAnalysis(k, random_state=0), windows, cv=5))) for k in FACTORS}
    results["factor cross-validation, train"] = cv
    assert max(cv, key=cv.get) == mc_rtt.FACTORS, cv
    print("factors", {k: round(v, 3) for k, v in cv.items()}, flush=True)

    dead = mc_rtt.dead_time(mc_rtt.PATH, split == "train") / (mc_rtt.WIDTH_MS / 1000)
    old_features, old_valid = mc_rtt.design(velocity, position, names, STEP21_LAG)
    old = mc_rtt.fit_model(counts, old_features, mc_rtt.runs(split, old_valid, "train"), mc_rtt.FACTORS)
    old.dead_bins = dead
    new = mc_rtt.fit_encoder()
    encoders = {"before (raw speed, 160 ms)": (old, old_features), "now (compressed speed, 120 ms)": (new, features)}

    n, units = counts.shape
    both = valid & old_valid
    train2, val2 = mc_rtt.runs(split, both, "train"), mc_rtt.runs(split, both, "val")
    decoder = WienerFilter(history=10, alpha=10.0).fit([counts[r] for r in train2], [velocity[r] for r in train2])
    hand_speed = np.hypot(*stack(velocity, val2).T)
    decoded = {"real hand speed": binned(hand_speed, lambda m: float(hand_speed[m].mean()) if m.any() else None),
               "decoded from real spikes": binned(hand_speed, lambda m: float(np.hypot(*stack_pred(decoder, counts, val2)[m].T).mean()))}
    decoding = {"Wiener R2 real -> real, val": decode(counts, counts, velocity * 100, train2, val2)}
    for label, (model, f) in encoders.items():
        rows, speeds = [], []
        for seed in range(SEEDS):
            sim = simulate_runs(model, f, train2 + val2, n, units, seed)
            rows.append(decode(sim, counts, velocity * 100, train2, val2))
            speeds.append(np.hypot(*stack_pred(decoder, sim, val2).T))
        decoding[f"Wiener R2 sim -> real, val, {label}"] = float(np.mean(rows))
        speed = np.mean(speeds, axis=0)
        decoded[f"decoded from simulated spikes, {label}"] = binned(hand_speed, lambda m: float(speed[m].mean()))
    results["decoding"] = decoding
    results["decoded speed by real hand speed, val (decoder fit on real spikes)"] = decoded
    print("decoding", decoding, flush=True)
    for label, row in decoded.items():
        print(f"  {label}: {[None if v is None else round(v, 3) for v in row.values()]}", flush=True)

    gains = {label: {f"{s:.2f} m/s": gain_by_speed(model, decoder, s) for s in PROBE_SPEEDS}
             for label, (model, _) in encoders.items()}
    results["decoder output per intended velocity, by intended speed"] = gains
    print("gain by intended speed", gains, flush=True)

    calibrated = {}
    for label, (model, _) in encoders.items():
        wiener = Calibration(model, seed=0, grid=4).model("wiener")
        calibrated[label] = {"gain by intended speed": {f"{s:.2f} m/s": gain_by_speed(model, wiener, s) for s in PROBE_SPEEDS},
                             "decoded speed while the user holds still, m/s": still_jitter(model, wiener)}
        print(label, "calibrated Wiener", calibrated[label], flush=True)
    results["the simulator's own Wiener (calibrated on the simulated user, seed 0, 4x4)"] = calibrated

    Path("results").mkdir(exist_ok=True)
    Path("results/speed_tuning.json").write_text(json.dumps(results, indent=1))


def stack_rates(model, features, chosen):
    return np.vstack([model.rates(features[r]) for r in chosen])


def stack_pred(decoder, counts, chosen):
    return np.vstack([decoder.predict(counts[r]) for r in chosen])


if __name__ == "__main__":
    sys.exit(main())
