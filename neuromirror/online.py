import time

import numpy as np
from scipy.signal import butter, sosfilt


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

    def find(self, stamp):
        first = max(0, self.count - self.capacity)
        _, stamps = self.read(first, self.count)
        hits = np.flatnonzero(np.isclose(stamps, stamp, rtol=0, atol=1e-9))
        return int(first + hits[0]) if hits.size else None


class LiveDecoder:
    def __init__(self, model, prior_mean, prior_std, channels, picks, featurize, rate,
                 band=(1.0, 40.0), tmin=0.5, tmax=3.5, labels=("T1", "T2"), warmup=5,
                 seconds=10.0, cleaner=None):
        if getattr(cleaner, "delay", 0):
            raise ValueError("the live decoder needs a cleaner with no lookahead")
        self.model = model
        self.cleaner = cleaner
        self.prior = (prior_mean, prior_std)
        self.channels = len(channels)
        self.picks = [channels.index(name) for name in picks]
        self.featurize = featurize
        self.rate = rate
        self.band = band
        self.offset = round(tmin * rate)
        self.length = round((tmax - tmin) * rate)
        self.labels = set(labels)
        self.warmup = warmup
        self.capacity = round(seconds * rate)
        self.stats = RunningStats(len(prior_mean))
        self.decisions = []

    def start_run(self):
        self.filter = StreamingBandpass(self.rate, self.band, self.channels)
        self.buffer = RingBuffer(self.channels, self.capacity)
        if self.cleaner is not None:
            self.cleaner.reset()
        self.cues = []
        self.trials = []

    def push_events(self, labels, stamps):
        for label, stamp in zip(labels, stamps):
            if label in self.labels:
                self.cues.append((label, float(stamp)))

    def push_data(self, chunk, stamps, arrival):
        began = time.perf_counter()
        filtered = self.filter.process(chunk)
        if self.cleaner is not None:
            filtered = self.cleaner.process(filtered)
        self.buffer.write(filtered - filtered.mean(axis=0), stamps)
        cleaned = time.perf_counter()
        waiting = []
        for label, stamp in self.cues:
            onset = self.buffer.find(stamp) if stamp <= stamps[-1] else None
            if onset is None:
                waiting.append((label, stamp))
            else:
                self.trials.append((label, onset + self.offset))
        self.cues = waiting
        ready = [t for t in self.trials if t[1] + self.length <= self.buffer.count]
        self.trials = [t for t in self.trials if t[1] + self.length > self.buffer.count]
        made = []
        for label, start in ready:
            made.append(self._decide(label, start, float(stamps[-1]), arrival,
                                     (cleaned - began) / len(ready)))
        return made

    def _decide(self, label, start, chunk_due, arrival, clean_time):
        t0 = time.perf_counter()
        data, stamps = self.buffer.read(start, start + self.length)
        row = self.featurize(data[self.picks][None])[0]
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
        decision = {
            "label": label,
            "prediction": prediction,
            "last_sample_due": float(stamps[-1]),
            "chunk_due": chunk_due,
            "arrival": arrival,
            "clean_ms": clean_time * 1e3,
            "features_ms": (t1 - t0) * 1e3,
            "scale_ms": (t2 - t1) * 1e3,
            "model_ms": (t3 - t2) * 1e3,
        }
        self.decisions.append(decision)
        return decision
