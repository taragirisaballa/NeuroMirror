import numpy as np


def geometric_median(points, iterations=1000, tolerance=1e-10):
    estimate = np.median(points, axis=0)
    for _ in range(iterations):
        distances = np.maximum(np.linalg.norm(points - estimate, axis=1), 1e-300)
        weights = 1.0 / distances
        updated = weights @ points / weights.sum()
        if np.linalg.norm(updated - estimate) <= tolerance * max(np.linalg.norm(estimate), 1e-300):
            return updated
        estimate = updated
    return estimate


class ASR:
    def __init__(self, rate, cutoff=20.0, window=0.5, step=16, max_removed=0.66, lookahead=0.0):
        self.rate = rate
        self.lookahead = round(lookahead * rate / step)
        self.delay = self.lookahead * step
        self.cutoff = cutoff
        self.step = step
        self.window = step * max(1, round(window * rate / step))
        self.max_removed = max_removed
        self.mixing = None

    def calibrate(self, data):
        channels, total = data.shape
        if total < 2 * self.window:
            raise ValueError("calibration needs at least two windows of data")
        starts = range(0, total - self.window + 1, self.window // 2)
        segments = [data[:, s : s + self.window] for s in starts]
        covariances = np.array([x @ x.T / self.window for x in segments])
        robust = geometric_median(covariances.reshape(len(covariances), -1))
        robust = robust.reshape(channels, channels)
        values, vectors = np.linalg.eigh((robust + robust.T) / 2)
        self.mixing = vectors @ np.diag(np.sqrt(np.maximum(values, 0))) @ vectors.T
        rms = np.sqrt(np.array([((vectors.T @ x) ** 2).mean(axis=1) for x in segments]))
        center = np.median(rms, axis=0)
        spread = 1.4826 * np.median(np.abs(rms - center), axis=0)
        self.threshold = np.diag(center + self.cutoff * spread) @ vectors.T
        self.channels = channels
        self.reset()
        return self

    def reset(self):
        if self.mixing is None:
            raise RuntimeError("calibrate before processing")
        identity = np.eye(self.channels)
        self._previous, self._current = identity, identity
        self._identity = (True, True)
        self._block = np.zeros((self.channels, self.step))
        self._filled = 0
        self._history = []
        self._pending = []
        self.removed = []
        self._blend = (1 - np.cos(np.pi * np.arange(1, self.step + 1) / self.step)) / 2

    def apply(self, data):
        self.reset()
        return np.concatenate([self.process(data), self.flush()], axis=1)

    def process(self, chunk):
        pieces = []
        done = 0
        while done < chunk.shape[1]:
            take = min(self.step - self._filled, chunk.shape[1] - done)
            lo, hi = self._filled, self._filled + take
            self._block[:, lo:hi] = chunk[:, done : done + take]
            self._block[:, hi:] = 0.0
            if not self.lookahead:
                pieces.append(self._reconstruct(self._block, lo, hi))
            self._filled, done = hi, done + take
            if self._filled == self.step:
                if self.lookahead:
                    self._pending.append(self._block.copy())
                self._advance()
                if self.lookahead and len(self._pending) == self.lookahead + 1:
                    pieces.append(self._reconstruct(self._pending.pop(0), 0, self.step))
        if not pieces:
            return np.empty((chunk.shape[0], 0))
        return np.concatenate(pieces, axis=1)

    def flush(self):
        if not self.lookahead:
            return np.empty((self.channels, 0))
        self._previous, self._identity = self._current, (self._identity[1], self._identity[1])
        tail = [self._reconstruct(block, 0, self.step) for block in self._pending]
        tail.append(self._reconstruct(self._block, 0, self._filled))
        self._pending, self._filled = [], 0
        return np.concatenate(tail, axis=1)

    def _reconstruct(self, block, lo, hi):
        if all(self._identity):
            return block[:, lo:hi].copy()
        weight = self._blend[lo:hi]
        old = (self._previous @ block)[:, lo:hi]
        new = (self._current @ block)[:, lo:hi]
        return (1 - weight) * old + weight * new

    def _advance(self):
        self._history.append(self._block.copy())
        self._history = self._history[-(self.window // self.step) :]
        self._filled = 0
        self._previous, self._identity = self._current, (self._identity[1], True)
        if len(self._history) * self.step < self.window:
            return
        recent = np.hstack(self._history)
        values, vectors = np.linalg.eigh(recent @ recent.T / self.window)
        keep = values < np.sum((self.threshold @ vectors) ** 2, axis=0)
        keep[: self.channels - int(self.max_removed * self.channels)] = True
        self.removed.append(int((~keep).sum()))
        if keep.all():
            self._current = np.eye(self.channels)
            return
        kept = keep[:, None] * (vectors.T @ self.mixing)
        self._current = self.mixing @ np.linalg.pinv(kept) @ vectors.T
        self._identity = (self._identity[0], False)
