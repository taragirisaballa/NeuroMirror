from pathlib import Path

import numpy as np

from neuromirror.encoding import FEATURE_SETS, EncodingModel, dead_time_from_intervals, kinematic_features
from neuromirror.session import open_session
from neuromirror.spikes import bin_counts

PATH = Path("data/raw/dandi/000129/sub-Indy_desc-train_behavior+ecephys.nwb")
WIDTH_MS = 20
POOL = 5
LAG_BINS = 6
SPEED_SCALE = 0.001
FACTORS = 8
MEMORY_MS = (50, 150, 500)
LEAD_BINS = 125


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


def with_lead(chosen, valid, bins=LEAD_BINS):
    gaps = np.concatenate([[-1], np.flatnonzero(~valid)])
    starts = [max(r.start - bins, int(gaps[np.searchsorted(gaps, r.start) - 1]) + 1) for r in chosen]
    return [slice(s, r.stop) for s, r in zip(starts, chosen)], [r.start - s for s, r in zip(starts, chosen)]


def design(velocity, position, names, lag):
    features = kinematic_features(shifted(velocity, lag), shifted(position, lag), names)
    return features, np.isfinite(features).all(axis=1) & np.isfinite(velocity).all(axis=1)


def fit_model(counts, features, train, factors=0, names=None, compress=0.0, memory_ms=(), valid=None):
    model = EncodingModel(factors=factors, pool=POOL, compress=compress, names=names,
                          memory=tuple(ms / WIDTH_MS for ms in memory_ms))
    led, lead = with_lead(train, valid) if memory_ms else (train, None)
    return model.fit([counts[r] for r in train], [features[r] for r in led], lead)


def intervals(ticks, units, n_units, per_bin, keep, resolution):
    out = []
    for u in range(n_units):
        t = np.sort(ticks[units == u])
        b = t // per_bin
        inside = (b < len(keep)) & keep[np.minimum(b, len(keep) - 1)]
        out.append(np.diff(t)[inside[1:] & inside[:-1]] * resolution)
    return np.concatenate(out)


def dead_time(path, keep):
    with open_session(path) as session:
        ticks, units = session.spikes.merged()
        resolution = float(session.spikes.resolution)
        n_units = len(session.spikes.units)
    per_bin = int(round(WIDTH_MS / 1000 / resolution))
    return dead_time_from_intervals(intervals(ticks, units, n_units, per_bin, keep, resolution))


def fit_encoder(path=PATH, lag=LAG_BINS, factors=FACTORS, memory_ms=()):
    counts, velocity, position, split = load(path)
    names = FEATURE_SETS["velocity + speed + position"]
    features, valid = design(velocity, position, names, lag)
    model = fit_model(counts, features, runs(split, valid, "train"), factors, names, SPEED_SCALE, memory_ms, valid)
    model.dead_bins = dead_time(path, split == "train") / (WIDTH_MS / 1000)
    return model
