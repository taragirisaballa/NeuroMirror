import numpy as np
from scipy.signal import welch

BANDS = {
    "theta": (4, 8),
    "mu": (8, 13),
    "low_beta": (13, 20),
    "high_beta": (20, 30),
    "gamma": (30, 40),
}


def band_features(trials, rate, channels):
    segment = min(int(rate), trials.shape[-1])
    freqs, power = welch(trials, fs=rate, nperseg=segment, axis=-1)
    total = power[..., (freqs >= 4) & (freqs < 40)].sum(axis=-1)
    columns, names = [], []
    for band, (low, high) in BANDS.items():
        band_power = power[..., (freqs >= low) & (freqs < high)].sum(axis=-1)
        columns += [np.log(band_power), band_power / total]
        names += [f"{c}/{band}/log_power" for c in channels]
        names += [f"{c}/{band}/relative_power" for c in channels]
    return np.concatenate(columns, axis=1), names


def standardize(features):
    std = features.std(axis=0)
    std[std == 0] = 1.0
    return (features - features.mean(axis=0)) / std


def running_standardize(features, prior_mean, prior_std, warmup=5):
    scaled = np.empty_like(features, dtype=float)
    for i, row in enumerate(features):
        if i < warmup:
            mean, std = prior_mean, prior_std
        else:
            mean, std = features[:i].mean(axis=0), features[:i].std(axis=0)
        scaled[i] = (row - mean) / np.where(std == 0, 1.0, std)
    return scaled
