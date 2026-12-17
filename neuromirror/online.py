import time
from collections import deque

import numpy as np
from scipy.signal import butter, sosfilt

from .network import linear_fill
from .riemann import RunningMean, covariances, tangent_vectors

TIE = 1e-6


class StreamingBandpass:
    def __init__(self, rate, band, channels, order=4):
        self.sos = butter(order, band, btype="bandpass", fs=rate, output="sos")
        self.state = np.zeros((self.sos.shape[0], channels, 2))

    def process(self, chunk):
        filtered, self.state = sosfilt(self.sos, chunk, axis=-1, zi=self.state)
        return filtered


class RunningStats:
    def __init__(self, size):
        self.count = 0
        self.mean = np.zeros(size)
        self._m2 = np.zeros(size)

    def update(self, row):
        self.count += 1
        delta = row - self.mean
        self.mean = self.mean + delta / self.count
        self._m2 = self._m2 + delta * (row - self.mean)

    @property
    def std(self):
        if self.count == 0:
            return np.zeros_like(self.mean)
        return np.sqrt(self._m2 / self.count)


class RingBuffer:
    def __init__(self, channels, capacity):
        self.capacity = capacity
        self.data = np.zeros((channels, capacity))
        self.stamps = np.zeros(capacity)
        self.count = 0

    def write(self, chunk, stamps):
        n = chunk.shape[1]
        if n > self.capacity:
            raise ValueError(f"chunk of {n} samples is larger than the buffer ({self.capacity})")
        index = (self.count + np.arange(n)) % self.capacity
        self.data[:, index] = chunk
        self.stamps[index] = stamps
        self.count += n

    def read(self, start, stop):
        if start < max(0, self.count - self.capacity) or stop > self.count or start > stop:
            raise IndexError(f"samples {start}-{stop} are not in the buffer")
        index = np.arange(start, stop) % self.capacity
        return self.data[:, index], self.stamps[index]

    def find(self, stamp, tolerance=1e-9):
        first = max(0, self.count - self.capacity)
        _, stamps = self.read(first, self.count)
        distance = np.abs(stamps - stamp)
        hits = np.flatnonzero(distance <= tolerance)
        if not hits.size:
            return None
        return int(first + hits[np.lexsort((-hits, distance[hits]))[0]])


class StreamDecoder:
    def __init__(self, model, channels, picks, rate, band=(1.0, 40.0), tmin=0.5, tmax=3.5,
                 labels=("T1", "T2"), seconds=10.0, cleaner=None, speed=1.0, fill_gaps=True,
                 max_missing=None):
        if getattr(cleaner, "delay", 0):
            raise ValueError("the live decoder needs a cleaner with no lookahead")
        self.model = model
        self.cleaner = cleaner
        self.spacing = 1.0 / (rate * speed)
        self.fill_gaps = fill_gaps
        self.max_missing = max_missing
        self.channels = len(channels)
        self.picks = [channels.index(name) for name in picks]
        self.rate = rate
        self.band = band
        self.offset = round(tmin * rate)
        self.length = round((tmax - tmin) * rate)
        self.labels = set(labels)
        self.capacity = round(seconds * rate)
        self.decisions = []

    def start_run(self):
        self.filter = StreamingBandpass(self.rate, self.band, self.channels)
        self.buffer = RingBuffer(self.channels, self.capacity)
        self.filled = RingBuffer(1, self.capacity)
        self._last = None
        self.gaps = []
        if self.cleaner is not None:
            self.cleaner.reset()
        self.cues = []
        self.trials = []

    def push_events(self, labels, stamps):
        for label, stamp in zip(labels, stamps):
            if label in self.labels:
                self.cues.append((label, float(stamp)))

    def _bridge(self, chunk, stamps):
        if self._last is None:
            previous, before = None, stamps[0] - self.spacing
        else:
            previous, before = self._last
        positions = np.rint((stamps - before) / self.spacing).astype(int)
        if positions[-1] == len(stamps) or not self.fill_gaps:
            return chunk, stamps, np.zeros(len(stamps))
        if np.any(np.diff(positions) < 1) or positions[0] < 1:
            raise ValueError("samples arrived out of order or duplicated, or closer together than "
                             "the sample spacing (does speed match the replay?)")
        total = positions[-1] + 1
        missing = np.ones(total, dtype=bool)
        missing[0] = False
        missing[positions] = False
        values = np.zeros((self.channels, total))
        times = np.zeros(total)
        values[:, positions], times[positions] = chunk, stamps
        values[:, 0] = chunk[:, 0] if previous is None else previous
        times[0] = before
        values, times = linear_fill(values, missing)[:, 1:], linear_fill(times, missing)[1:]
        flags = missing[1:].astype(float)
        edges = np.flatnonzero(np.diff(np.concatenate([[0.0], flags, [0.0]])))
        for first, last in zip(edges[::2], edges[1::2]):
            self.gaps.append({"sample": self.buffer.count + int(first), "length": int(last - first)})
        return values, times, flags

    def push_data(self, chunk, stamps, arrival):
        began = time.perf_counter()
        chunk, stamps, flags = self._bridge(chunk, stamps)
        self._last = (chunk[:, -1].copy(), float(stamps[-1]))
        filtered = self.filter.process(chunk)
        if self.cleaner is not None:
            filtered = self.cleaner.process(filtered)
        self.buffer.write(filtered - filtered.mean(axis=0), stamps)
        self.filled.write(flags[None], stamps)
        self._after_write(float(stamps[-1]), arrival)
        cleaned = time.perf_counter()
        waiting = []
        half = self.spacing / 2
        for label, stamp in self.cues:
            if stamp + half > stamps[-1]:
                waiting.append((label, stamp))
                continue
            onset = self._place(stamp)
            if onset is not None:
                self.trials.append((label, onset + self.offset))
            else:
                self.decisions.append({"label": label, "prediction": None, "reason": "no data",
                                       "missing": 1.0})
        self.cues = waiting
        ready = [t for t in self.trials if t[1] + self.length <= self.buffer.count]
        self.trials = [t for t in self.trials if t[1] + self.length > self.buffer.count]
        made = []
        for label, start in ready:
            made.append(self._decide(label, start, float(stamps[-1]), arrival,
                                     (cleaned - began) / len(ready)))
        return made

    def _place(self, stamp):
        nearest = self.buffer.find(stamp, self.spacing)
        if nearest is None:
            return None
        known = self.buffer.read(nearest, nearest + 1)[1][0]
        sample = nearest + int(np.floor((stamp - known) / self.spacing + 0.5 + TIE))
        if not max(0, self.buffer.count - self.capacity) <= sample < self.buffer.count:
            return None
        found = self.buffer.read(sample, sample + 1)[1][0]
        return sample if abs(found - stamp) <= self.spacing * (0.5 + TIE) else None

    def _after_write(self, chunk_due, arrival):
        pass

    def _decide(self, label, start, chunk_due, arrival, clean_time):
        data, stamps = self.buffer.read(start, start + self.length)
        missing = float(self.filled.read(start, start + self.length)[0].mean())
        if self.max_missing is not None and missing > self.max_missing:
            decision = {"label": label, "prediction": None, "reason": "missing data",
                        "missing": missing, "last_sample_due": float(stamps[-1])}
            self.decisions.append(decision)
            return decision
        prediction, timings = self._classify(data[self.picks], start + self.length)
        decision = {
            "label": label,
            "prediction": prediction,
            "missing": missing,
            "last_sample_due": float(stamps[-1]),
            "chunk_due": chunk_due,
            "arrival": arrival,
            "clean_ms": clean_time * 1e3,
            **timings,
        }
        self.decisions.append(decision)
        return decision


class LiveDecoder(StreamDecoder):
    def __init__(self, model, prior_mean, prior_std, channels, picks, featurize, rate, warmup=5,
                 **options):
        super().__init__(model, channels, picks, rate, **options)
        self.prior = (prior_mean, prior_std)
        self.featurize = featurize
        self.warmup = warmup
        self.stats = RunningStats(len(prior_mean))

    def _classify(self, data, stop):
        t0 = time.perf_counter()
        row = self.featurize(data[None])[0]
        t1 = time.perf_counter()
        if self.stats.count < self.warmup:
            mean, std = self.prior
        else:
            mean, std = self.stats.mean, self.stats.std
        scaled = (row - mean) / np.where(std == 0, 1.0, std)
        self.stats.update(row)
        t2 = time.perf_counter()
        prediction = int(self.model.predict(scaled[None])[0])
        t3 = time.perf_counter()
        return prediction, {"features_ms": (t1 - t0) * 1e3, "scale_ms": (t2 - t1) * 1e3,
                            "model_ms": (t3 - t2) * 1e3}


class LiveRiemannDecoder(StreamDecoder):
    def __init__(self, model, channels, picks, rate, band=(8.0, 30.0), window=1.0, step=0.25,
                 memory=None, restart=None, window_model=None, trigger=None, **options):
        super().__init__(model, channels, picks, rate, band=band, **options)
        self.window_model = window_model
        self.trigger = trigger
        self.windows = []
        self.commands = []
        self.run = -1
        self.window = round(window * rate)
        self.step = round(step * rate)
        windows = None if memory is None else round(memory / step)
        self.restart = None if restart is None else round(restart / step)
        self.running = RunningMean(len(picks), memory=windows)

    def start_run(self):
        super().start_run()
        self.next_end = self.window
        self.references = deque(maxlen=self.capacity // self.step + 1)
        self.seen_changes = 0
        self.run += 1
        if self.trigger is not None:
            self.trigger.reset()

    def _after_write(self, chunk_due, arrival):
        if self.restart is not None and self.cleaner is not None:
            changes = len(self.cleaner.changes)
            if changes > self.seen_changes:
                self.running.count = min(self.running.count, self.restart)
            self.seen_changes = changes
        while self.next_end <= self.buffer.count:
            t0 = time.perf_counter()
            data, stamps = self.buffer.read(self.next_end - self.window, self.next_end)
            covariance = covariances(data[self.picks][None])
            self.running.update(covariance[0])
            self.references.append((self.next_end, self.running.value))
            if self.window_model is not None:
                self._decode_window(covariance, float(stamps[-1]), chunk_due, arrival, t0)
            self.next_end += self.step

    def _decode_window(self, covariance, last_sample_due, chunk_due, arrival, t0):
        vector = tangent_vectors(covariance, self.running.value)
        t1 = time.perf_counter()
        proba = self.window_model.predict_proba(vector)[0]
        command = self.trigger.step(proba) if self.trigger is not None else None
        t2 = time.perf_counter()
        record = {"run": self.run, "sample": self.next_end, "proba": proba, "command": command,
                  "last_sample_due": last_sample_due, "chunk_due": chunk_due, "arrival": arrival,
                  "clean_ms": 0.0, "features_ms": (t1 - t0) * 1e3, "scale_ms": 0.0,
                  "model_ms": (t2 - t1) * 1e3}
        self.windows.append(record)
        if command is not None:
            self.commands.append(record)

    def reference(self, stop):
        for end, value in reversed(self.references):
            if end <= stop:
                return value
        raise LookupError(f"no reference window ends by sample {stop}")

    def _classify(self, data, stop):
        t0 = time.perf_counter()
        vector = tangent_vectors(covariances(data[None]), self.reference(stop))
        t1 = time.perf_counter()
        prediction = int(self.model.predict(vector)[0])
        t2 = time.perf_counter()
        return prediction, {"features_ms": (t1 - t0) * 1e3, "scale_ms": 0.0,
                            "model_ms": (t2 - t1) * 1e3}
