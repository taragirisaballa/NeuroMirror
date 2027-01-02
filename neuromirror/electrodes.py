from dataclasses import dataclass
from pathlib import Path

import numpy as np

from neuromirror import mc_rtt
from neuromirror.encoding import FEATURE_SETS, DeadTime, EncodingModel, dead_time_from_intervals

PATH = Path("data/raw/zenodo/3854034/indy_20170131_02.mat")
CHANNELS = 96
DT = mc_rtt.WIDTH_MS / 1000
READOUTS = ("crossings", "sorted")
FINE = 5
SIZE_GRID = np.linspace(0.0, 1.0, 101)
NEURONS = {"mc-rtt": "MC_RTT's sorted neurons", "mc-rtt memory": "MC_RTT's neurons with a memory of the movement",
           "crossings": "96 electrodes, every threshold crossing", "sorted": "96 electrodes, sorted neurons"}


@dataclass
class ArrayRecording:
    counts: np.ndarray
    channel: np.ndarray
    is_sorted: np.ndarray
    sizes: list
    times: list
    velocity: np.ndarray
    position: np.ndarray

    def crossings(self):
        return np.stack([self.counts[:, self.channel == c].sum(axis=1) for c in range(CHANNELS)], axis=1)


def load(path=PATH, least=20):
    import h5py

    with h5py.File(path, "r") as f:
        t, cursor = f["t"][0], f["cursor_pos"][()] / 1000
        n = int((t[-1] - t[0]) / DT)
        edges, fine = t[0] + np.arange(n + 1) * DT, t[0] + (np.arange(n * FINE) + 0.5) * DT / FINE
        binned = lambda x: np.column_stack([np.interp(fine, t, x[k]) for k in (0, 1)]).reshape(n, FINE, 2).mean(axis=1)
        position, velocity = binned(cursor), binned(np.gradient(cursor, t, axis=1))
        counts, channel, is_sorted, sizes, times = [], [], [], [], []
        for c in range(CHANNELS):
            for slot in range(f["spikes"].shape[0]):
                spikes, shapes = f[f["spikes"][slot, c]], f[f["wf"][slot, c]]
                if spikes.attrs.get("MATLAB_empty", 0) or spikes.size < least:
                    continue
                shapes = shapes[()]
                counts.append(np.histogram(spikes[()].ravel(), edges)[0])
                sizes.append(-shapes.min(axis=0 if shapes.shape[1] == spikes.size else 1))
                times.append(np.sort(spikes[()].ravel()))
                channel.append(c)
                is_sorted.append(slot > 0)
    return ArrayRecording(np.column_stack(counts), np.array(channel), np.array(is_sorted), sizes, times, velocity,
                          position)


def lockout(recording):
    gaps = [np.diff(np.sort(np.concatenate([recording.times[i] for i in np.flatnonzero(recording.channel == c)])))
            for c in np.unique(recording.channel)]
    return dead_time_from_intervals(np.concatenate(gaps))


def size_over_threshold(recording):
    out = np.empty((len(recording.sizes), len(SIZE_GRID)))
    for c in np.unique(recording.channel):
        mine = np.flatnonzero(recording.channel == c)
        threshold = max(np.percentile(np.concatenate([recording.sizes[i] for i in mine]), 1), 1e-9)
        for i in mine:
            out[i] = np.quantile(recording.sizes[i], SIZE_GRID) / threshold
    return out


class ElectrodeArray:
    def __init__(self, model, channel, is_sorted, sizes, dead_bins, readout="crossings"):
        if readout not in READOUTS:
            raise ValueError(f"readout must be one of {list(READOUTS)}")
        order = np.argsort(channel, kind="stable")
        if not np.array_equal(order, np.arange(len(channel))):
            raise ValueError("sources must be in channel order")
        self.model, self.channel, self.is_sorted = model, np.asarray(channel), np.asarray(is_sorted)
        self.sizes, self.dead_bins, self.readout = np.asarray(sizes), dead_bins, readout
        self.full = np.array([self.seen(row, 1.0) for row in self.sizes])
        self.used = np.unique(self.channel)
        self.slot = np.searchsorted(self.used, self.channel)
        self.mates = [np.flatnonzero((self.channel == c) & (np.arange(len(self.channel)) != i))
                      for i, c in enumerate(self.channel)]

    @staticmethod
    def seen(sizes, shrink):
        return 1.0 - float(np.interp(1.0, sizes * shrink, SIZE_GRID))

    @property
    def units(self):
        return len(self.used) if self.readout == "crossings" else int(self.is_sorted.sum())

    def kept(self, shrink):
        return np.clip([self.seen(row, shrink) for row in self.sizes] / np.maximum(self.full, 1e-9), 0.0, 1.0)

    def read(self, readout):
        return ElectrodeArray(self.model, self.channel, self.is_sorted, self.sizes, self.dead_bins, readout)

    def live(self, rng, shared=True):
        return LiveArray(self, rng, shared)


class LiveArray:
    def __init__(self, array, rng, shared=True):
        self.array, self.rng = array, rng
        self.neurons = array.model.live(rng, shared)
        self.detector = DeadTime(array.dead_bins, len(array.used), rng)
        self.shrink, self.kept = 1.0, None

    def source_turn(self, turn):
        a = self.array
        if a.readout == "crossings":
            return np.asarray(turn)[a.slot]
        out = np.zeros(len(a.channel))
        out[a.is_sorted] = turn
        return out

    def step(self, features, turn=None, shrink=1.0, loudness=None, heard=None, mistakes=0.0):
        a, rng = self.array, self.rng
        rates = self.neurons.rates(features, None if turn is None else self.source_turn(turn))
        if heard is not None:
            rates = rates[heard]
        if shrink != self.shrink:
            self.shrink, self.kept = shrink, a.kept(shrink)
        if self.kept is not None:
            rates = rates * self.kept
        if loudness is not None:
            rates = rates * loudness
        by_channel = np.bincount(a.slot, rates, minlength=len(a.used))
        crossings = self.detector.step(by_channel, rng)
        if a.readout == "crossings":
            return crossings
        which = np.repeat(np.arange(len(a.used)), crossings)
        ends = np.cumsum(rates)
        before = np.concatenate([[0.0], np.cumsum(by_channel)])[which]
        source = np.searchsorted(ends, before + rng.random(len(which)) * by_channel[which], side="right")
        source = np.minimum(source, len(rates) - 1)
        if mistakes:
            for k in np.flatnonzero(rng.random(len(source)) < mistakes):
                mates = a.mates[source[k]]
                if len(mates):
                    source[k] = mates[rng.integers(len(mates))]
        return np.bincount(source, minlength=len(rates))[a.is_sorted]


def fit_array(path=PATH, readout="crossings", memory_ms=(), factors=mc_rtt.FACTORS, recording=None, keep=None):
    recording = load(path) if recording is None else recording
    names = FEATURE_SETS["velocity + speed + position"]
    features, valid = mc_rtt.design(recording.velocity, recording.position, names, mc_rtt.LAG_BINS)
    keep = np.ones(len(valid), dtype=bool) if keep is None else keep
    runs = mc_rtt.runs(np.where(keep, "fit", ""), valid, "fit")
    model = mc_rtt.fit_model(recording.counts, features, runs, factors, names, mc_rtt.SPEED_SCALE, memory_ms, valid)
    return ElectrodeArray(model, recording.channel, recording.is_sorted, size_over_threshold(recording),
                          lockout(recording) / DT, readout)


def find(array_path=None):
    array_path = Path(array_path or PATH)
    if not array_path.exists():
        raise OSError(f"{array_path} not found; it comes from https://zenodo.org/records/3854034")
    return array_path


def make_neurons(name, path=None, array_path=None):
    if name not in NEURONS:
        raise ValueError(f"neurons must be one of {list(NEURONS)}")
    if name == "mc-rtt":
        return mc_rtt.fit_encoder(path or mc_rtt.PATH)
    if name == "mc-rtt memory":
        return mc_rtt.fit_encoder(path or mc_rtt.PATH, memory_ms=mc_rtt.MEMORY_MS)
    return fit_array(find(array_path), name, mc_rtt.MEMORY_MS)
