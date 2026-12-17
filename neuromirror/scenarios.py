import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import tukey

BLOCK = 256
TEMPORAL = ["Ft7", "Ft8", "T7", "T8", "T9", "T10", "Tp7", "Tp8", "T3", "T4"]


def keyed_noise(seed, stream, start, stop, channels):
    first, last = start // BLOCK, (stop - 1) // BLOCK
    blocks = [
        np.random.default_rng([seed, stream, block]).standard_normal((channels, BLOCK))
        for block in range(first, last + 1)
    ]
    offset = start - first * BLOCK
    return np.concatenate(blocks, axis=1)[:, offset : offset + stop - start]


def electrode_positions(channels):
    import mne

    montage = mne.channels.make_standard_montage("colin27_1005")
    positions = {k.lower(): v for k, v in montage.get_positions()["ch_pos"].items()}
    missing = [name for name in channels if name.lower() not in positions]
    if missing:
        raise ValueError(f"no standard position for {', '.join(missing)}")
    return np.array([positions[name.lower()] for name in channels])


def _segment_distance(points, a, b):
    direction = b - a
    t = np.clip((points - a) @ direction / (direction @ direction), 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * direction), axis=1)


class Scenario:
    kind = "scenario"
    stream = 0

    def __init__(self, rate, channels, n_samples, seed=0):
        self.rate = rate
        self.channels = list(channels)
        self.n_samples = n_samples
        self.seed = seed
        self.events = []
        self._rng = np.random.default_rng([seed, self.stream])

    @classmethod
    def from_recording(cls, recording, **options):
        return cls(recording.sampling_rate, [c.name for c in recording.channels],
                   recording.n_samples, **options)

    def transform(self, data, start):
        if data.shape[0] != len(self.channels):
            raise ValueError(f"expected {len(self.channels)} channels, got {data.shape[0]}")
        out = np.array(data, dtype=float, copy=True)
        self._apply(out, start)
        return out

    def describe(self):
        return {"kind": self.kind, "seed": self.seed}

    def _apply(self, data, start):
        raise NotImplementedError

    def _index(self, names):
        lower = [c.lower() for c in self.channels]
        return [lower.index(name.lower()) for name in names if name.lower() in lower]

    def _poisson_onsets(self, per_minute, longest):
        onsets, t = [], 0.0
        duration = self.n_samples / self.rate
        while per_minute > 0:
            gap = self._rng.exponential(60.0 / per_minute)
            t += max(gap, longest + 0.1) if onsets else gap
            if t + longest > duration:
                return onsets
            onsets.append(t)
        return onsets


class _Overlay(Scenario):
    def __init__(self, rate, channels, n_samples, seed=0):
        super().__init__(rate, channels, n_samples, seed)
        self._overlays = []

    def _add_event(self, onset, rows, waveform, **details):
        first = round(onset * self.rate)
        self._overlays.append((first, first + waveform.shape[1], rows, waveform))
        self.events.append({
            "kind": self.kind,
            "onset": first / self.rate,
            "duration": waveform.shape[1] / self.rate,
            "channels": [self.channels[i] for i in rows],
            **details,
        })

    def _apply(self, data, start):
        stop = start + data.shape[1]
        for first, last, rows, waveform in self._overlays:
            lo, hi = max(first, start), min(last, stop)
            if lo < hi:
                data[rows, lo - start : hi - start] += waveform[:, lo - first : hi - first]


class Blinks(_Overlay):
    kind = "blinks"
    stream = 1

    def __init__(self, rate, channels, n_samples, per_minute=15.0, amplitude=150e-6,
                 spread=0.045, seed=0):
        super().__init__(rate, channels, n_samples, seed)
        self.per_minute, self.amplitude, self.spread = per_minute, amplitude, spread
        positions = electrode_positions(self.channels)
        fp1, fp2 = electrode_positions(["Fp1", "Fp2"])
        weights = np.exp(-_segment_distance(positions, fp1, fp2) / spread)
        rows = np.flatnonzero(weights > 0.01)
        for onset in self._poisson_onsets(per_minute, 0.4):
            length = round(self._rng.uniform(0.3, 0.4) * rate)
            peak = amplitude * self._rng.uniform(0.7, 1.3)
            shape = np.sin(np.pi * np.arange(length) / length) ** 2
            self._add_event(onset, rows, peak * weights[rows, None] * shape, peak=peak)

    def describe(self):
        return {**super().describe(), "per_minute": self.per_minute, "amplitude": self.amplitude}


class _CueLocked(_Overlay):
    @classmethod
    def from_recording(cls, recording, **options):
        cues = [(e.onset, e.label) for e in recording.events]
        return super().from_recording(recording, cues=cues, **options)

    def _probability(self, label):
        if isinstance(self.probability, dict):
            return self.probability.get(label, 0.0)
        return self.probability


class CueBlinks(_CueLocked):
    kind = "cue_blinks"
    stream = 6

    def __init__(self, rate, channels, n_samples, cues, probability=0.8, latency=(0.3, 0.6),
                 amplitude=150e-6, spread=0.045, labels=("T1", "T2"), seed=0):
        super().__init__(rate, channels, n_samples, seed)
        self.probability, self.amplitude = probability, amplitude
        positions = electrode_positions(self.channels)
        fp1, fp2 = electrode_positions(["Fp1", "Fp2"])
        weights = np.exp(-_segment_distance(positions, fp1, fp2) / spread)
        rows = np.flatnonzero(weights > 0.01)
        for onset, label in cues:
            if label not in labels:
                continue
            chance, delay = self._rng.uniform(), self._rng.uniform(*latency)
            length = round(self._rng.uniform(0.3, 0.4) * rate)
            peak = amplitude * self._rng.uniform(0.7, 1.3)
            start = onset + delay
            if chance >= self._probability(label) or round(start * rate) + length > n_samples:
                continue
            shape = np.sin(np.pi * np.arange(length) / length) ** 2
            self._add_event(start, rows, peak * weights[rows, None] * shape, peak=peak, cue=label)

    def describe(self):
        return {**super().describe(), "probability": self.probability, "amplitude": self.amplitude}


class Saccades(_CueLocked):
    kind = "saccades"
    stream = 7

    def __init__(self, rate, channels, n_samples, cues, amplitude=50e-6,
                 directions=(("T1", -1.0), ("T2", 1.0)), latency=(0.15, 0.3), hold=4.0,
                 rise=0.04, spread=0.03, probability=1.0, seed=0):
        super().__init__(rate, channels, n_samples, seed)
        self.probability, self.amplitude = probability, amplitude
        directions = dict(directions)
        positions = electrode_positions(self.channels)
        fp1, fp2 = electrode_positions(["Fp1", "Fp2"])
        lateral = positions[:, 0] - (fp1[0] + fp2[0]) / 2
        weights = lateral * np.exp(-_segment_distance(positions, fp1, fp2) / spread)
        weights /= np.abs(weights).max()
        rows = np.flatnonzero(np.abs(weights) > 0.01)
        edge = round(rise * rate)
        ramp = (1 - np.cos(np.pi * np.arange(1, edge + 1) / edge)) / 2
        for onset, label in cues:
            if label not in directions:
                continue
            chance, delay = self._rng.uniform(), self._rng.uniform(*latency)
            start = onset + delay
            steady = round((hold - delay) * rate)
            if chance >= self._probability(label) or round(start * rate) + steady + 2 * edge > n_samples:
                continue
            shape = np.concatenate([ramp, np.ones(steady), ramp[::-1]])
            peak = directions[label] * amplitude
            self._add_event(start, rows, peak * weights[rows, None] * shape, peak=peak, cue=label)

    def describe(self):
        return {**super().describe(), "amplitude": self.amplitude}


class Muscle(_Overlay):
    kind = "muscle"
    stream = 2

    def __init__(self, rate, channels, n_samples, per_minute=6.0, amplitude=30e-6,
                 band=(20.0, 60.0), sites=TEMPORAL, seed=0):
        super().__init__(rate, channels, n_samples, seed)
        self.per_minute, self.amplitude = per_minute, amplitude
        high = min(band[1], 0.45 * rate)
        sos = butter(4, (band[0], high), btype="bandpass", fs=rate, output="sos")
        rows = self._index(sites)
        if not rows:
            lateral = np.abs(electrode_positions(self.channels)[:, 0])
            rows = sorted(np.argsort(-lateral, kind="stable")[:4].tolist())
        self.sites = [self.channels[i] for i in rows]
        for onset in self._poisson_onsets(per_minute, 2.0):
            length = round(self._rng.uniform(0.5, 2.0) * rate)
            burst = sosfiltfilt(sos, self._rng.standard_normal((len(rows), length + 200)), axis=1)
            burst = burst[:, 100:-100]
            burst *= amplitude / burst.std(axis=1, keepdims=True) * tukey(length, 0.2)
            self._add_event(onset, rows, burst, rms=amplitude)

    def describe(self):
        return {**super().describe(), "per_minute": self.per_minute, "amplitude": self.amplitude,
                "sites": self.sites}


class LineNoise(Scenario):
    kind = "line_noise"
    stream = 3

    def __init__(self, rate, channels, n_samples, frequency=60.0, amplitude=20e-6, seed=0):
        super().__init__(rate, channels, n_samples, seed)
        self.frequency, self.amplitude = frequency, amplitude
        self.gains = amplitude * self._rng.uniform(0.5, 1.5, len(self.channels))
        self.phases = self._rng.uniform(0, 2 * np.pi, len(self.channels))
        self.events.append({"kind": self.kind, "onset": 0.0, "duration": n_samples / rate,
                            "channels": self.channels, "frequency": frequency})

    def _apply(self, data, start):
        t = np.arange(start, start + data.shape[1]) / self.rate
        data += self.gains[:, None] * np.sin(2 * np.pi * self.frequency * t + self.phases[:, None])

    def describe(self):
        return {**super().describe(), "frequency": self.frequency, "amplitude": self.amplitude}


class Drift(Scenario):
    kind = "drift"
    stream = 4

    def __init__(self, rate, channels, n_samples, amplitude=50e-6, highest=0.5, components=5,
                 seed=0):
        super().__init__(rate, channels, n_samples, seed)
        self.amplitude, self.highest = amplitude, highest
        shape = (len(self.channels), components)
        self.freqs = self._rng.uniform(0.01, highest, shape)
        self.phases = self._rng.uniform(0, 2 * np.pi, shape)
        self.gain = amplitude / np.sqrt(components / 2)
        self.events.append({"kind": self.kind, "onset": 0.0, "duration": n_samples / rate,
                            "channels": self.channels, "highest": highest})

    def _apply(self, data, start):
        t = np.arange(start, start + data.shape[1]) / self.rate
        for k in range(self.freqs.shape[1]):
            data += self.gain * np.sin(
                2 * np.pi * self.freqs[:, k, None] * t + self.phases[:, k, None]
            )

    def describe(self):
        return {**super().describe(), "amplitude": self.amplitude, "highest": self.highest}


class BadChannels(Scenario):
    kind = "bad_channels"
    stream = 5

    def __init__(self, rate, channels, n_samples, names, mode="flat", amplitude=100e-6,
                 onset=0.0, seed=0):
        super().__init__(rate, channels, n_samples, seed)
        if mode not in ("flat", "noisy"):
            raise ValueError("mode must be 'flat' or 'noisy'")
        self.rows = self._index(names)
        if len(self.rows) != len(names):
            raise ValueError("some bad channels are not in this recording")
        self.mode, self.amplitude, self.first = mode, amplitude, round(onset * rate)
        self.events.append({"kind": self.kind, "onset": self.first / rate,
                            "duration": (n_samples - self.first) / rate,
                            "channels": list(names), "mode": mode})

    def _apply(self, data, start):
        lo = max(self.first - start, 0)
        if lo >= data.shape[1]:
            return
        if self.mode == "flat":
            data[self.rows, lo:] = 0.0
        else:
            noise = keyed_noise(self.seed, self.stream, start + lo, start + data.shape[1],
                                len(self.rows))
            data[self.rows, lo:] += self.amplitude * noise

    def describe(self):
        return {**super().describe(), "mode": self.mode, "channels": [self.channels[i] for i in self.rows]}
