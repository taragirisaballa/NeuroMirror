import numpy as np
from numpy.polynomial.legendre import legval
from scipy.signal import iirnotch, sosfilt, tf2sos

from .scenarios import electrode_positions


def unit_sphere(positions):
    positions = np.asarray(positions, dtype=float)
    design = np.hstack([2 * positions, np.ones((len(positions), 1))])
    center = np.linalg.lstsq(design, (positions**2).sum(axis=1), rcond=None)[0][:3]
    centered = positions - center
    return centered / np.linalg.norm(centered, axis=1, keepdims=True)


def spline_kernel(cosines, stiffness=4, terms=50):
    n = np.arange(1, terms + 1)
    factors = (2 * n + 1) / (n * (n + 1)) ** stiffness / (4 * np.pi)
    return legval(np.clip(cosines, -1.0, 1.0), np.concatenate([[0.0], factors]))


class SphericalSpline:
    def __init__(self, positions, alpha=1e-5, stiffness=4, terms=50):
        unit = unit_sphere(positions)
        self.kernel = spline_kernel(unit @ unit.T, stiffness, terms)
        self.alpha = alpha
        self._systems = {}

    def _inverse(self, good):
        key = tuple(int(i) for i in good)
        if key not in self._systems:
            if len(self._systems) > 256:
                self._systems.clear()
            n = len(good)
            system = np.zeros((n + 1, n + 1))
            system[:n, :n] = self.kernel[np.ix_(good, good)] + self.alpha * np.eye(n)
            system[:n, n] = system[n, :n] = 1.0
            self._systems[key] = np.linalg.pinv(system)
        return self._systems[key]

    def interpolate(self, good, targets):
        inverse = self._inverse(good)
        rows = np.hstack([self.kernel[np.ix_(targets, good)], np.ones((len(targets), 1))])
        return rows @ inverse[:, : len(good)]

    def leave_one_out(self, good):
        inverse = self._inverse(good)[: len(good), : len(good)]
        return np.eye(len(good)) - inverse / np.diag(inverse)[:, None]


def _correlation(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    scale = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return np.divide((a * b).sum(axis=1), scale, out=np.zeros(len(a)), where=scale > 0)


def _fisher(correlation):
    return np.arctanh(np.clip(correlation, -0.999, 0.999))


def calibrate(surveys, quantile=5.0):
    names = [n for n in surveys[0] if all(n in s for s in surveys)]
    return {n: float(np.percentile(np.concatenate([s[n] for s in surveys]), quantile)) for n in names}


class BadChannelRepair:
    delay = 0

    def __init__(self, rate, channels, window=1.0, step=0.25, good=0.8, broken=0.3,
                 alarm=4.0, recovery=8.0, flat=0.01, max_bad=0.5, positions=None, normal=None,
                 line_frequency=None):
        self.names = list(channels)
        self.channels = len(self.names)
        self.rate = rate
        positions = electrode_positions(self.names) if positions is None else positions
        self.spline = SphericalSpline(positions)
        self.step = max(1, round(step * rate))
        self.window = self.step * max(1, round(window * rate / self.step))
        good = np.full(self.channels, np.arctanh(good))
        if normal is not None:
            good = np.minimum(good, [normal.get(n, np.inf) for n in self.names])
        self.reference = (good + np.arctanh(broken)) / 2
        self.alarm, self.recovery, self.flat = alarm, recovery, flat
        self.max_bad = int(max_bad * self.channels)
        self.notch = None
        if line_frequency is not None and line_frequency < rate / 2:
            self.notch = tf2sos(*iirnotch(line_frequency, 30.0, fs=rate))
        self._blend = (1 - np.cos(np.pi * np.arange(1, self.step + 1) / self.step)) / 2
        self.reset()

    def reset(self):
        identity = np.eye(self.channels)
        self._previous, self._current = identity, identity
        self._identity = (True, True)
        self._block = np.zeros((self.channels, self.step))
        self._filled = 0
        self._history = []
        self.position = 0
        self.bad = np.zeros(self.channels, dtype=bool)
        self.evidence = np.zeros(self.channels)
        self.changes = []
        if self.notch is not None:
            self._notch_state = np.zeros((len(self.notch), self.channels, 2))

    def apply(self, data):
        self.reset()
        return self.process(data)

    def _without_line(self, data):
        if self.notch is None:
            return data
        data, self._notch_state = sosfilt(self.notch, data, axis=-1, zi=self._notch_state)
        return data

    def survey(self, data):
        self.reset()
        data = self._without_line(data)
        scores = []
        for end in range(self.window, data.shape[1] + 1, self.step):
            measured = self.measure(data[:, end - self.window : end])
            if measured is not None:
                scores.append(_fisher(measured["correlation"]))
        scores = np.array(scores).reshape(-1, self.channels)
        return {n: scores[:, i] for i, n in enumerate(self.names)}

    def process(self, chunk):
        pieces = []
        done = 0
        while done < chunk.shape[1]:
            take = min(self.step - self._filled, chunk.shape[1] - done)
            lo, hi = self._filled, self._filled + take
            self._block[:, lo:hi] = chunk[:, done : done + take]
            self._block[:, hi:] = 0.0
            pieces.append(self._repair(lo, hi))
            self._filled, done = hi, done + take
            self.position += take
            if self._filled == self.step:
                self._advance()
        if not pieces:
            return np.empty((chunk.shape[0], 0))
        return np.concatenate(pieces, axis=1)

    @property
    def bad_names(self):
        return [self.names[i] for i in np.flatnonzero(self.bad)]

    def _repair(self, lo, hi):
        if all(self._identity):
            return self._block[:, lo:hi].copy()
        new = (self._current @ self._block)[:, lo:hi]
        if self._previous is self._current:
            return new
        weight = self._blend[lo:hi]
        old = (self._previous @ self._block)[:, lo:hi]
        return (1 - weight) * old + weight * new

    def _advance(self):
        self._history.append(self._without_line(self._block.copy()))
        self._history = self._history[-(self.window // self.step) :]
        self._filled = 0
        self._previous, self._identity = self._current, (self._identity[1], self._identity[1])
        if len(self._history) * self.step < self.window:
            return
        measured = self.measure(np.hstack(self._history))
        if measured is None:
            return
        score = _fisher(measured["correlation"])
        step = np.where(self.bad, score - self.reference, self.reference - score)
        self.evidence = np.maximum(0.0, self.evidence + step)
        switch = self.bad & (self.evidence > self.recovery)
        waiting = np.flatnonzero(~self.bad & (self.evidence > self.alarm))
        room = self.max_bad - int(self.bad.sum() - switch.sum())
        waiting = waiting[np.argsort(-self.evidence[waiting], kind="stable")][: max(room, 0)]
        switch[waiting] = True
        if not switch.any():
            return
        bad = self.bad ^ switch
        for i in np.flatnonzero(switch):
            reason = "flat" if measured["flat"][i] else "uncorrelated"
            self.changes.append({"sample": self.position, "time": self.position / self.rate,
                                 "channel": self.names[i], "bad": bool(bad[i]),
                                 "reason": reason if bad[i] else None})
        self.evidence[switch] = 0.0
        self.bad = bad
        self._current = self.repair_matrix(bad)
        self._identity = (self._identity[0], not bad.any())

    def repair_matrix(self, bad):
        matrix = np.eye(self.channels)
        if bad.any():
            good, broken = np.flatnonzero(~bad), np.flatnonzero(bad)
            matrix[broken] = 0.0
            matrix[np.ix_(broken, good)] = self.spline.interpolate(good, broken)
        return matrix

    def measure(self, data):
        q75, q25 = np.percentile(data, [75, 25], axis=1)
        amplitude = 0.7413 * (q75 - q25)
        middle = np.median(amplitude)
        if middle <= 0:
            return None
        flat = amplitude <= self.flat * middle
        good = np.flatnonzero(~(flat | self.bad))
        if len(good) < 4:
            return None
        predicted = np.empty_like(data)
        predicted[good] = self.spline.leave_one_out(good) @ data[good]
        others = np.flatnonzero(~np.isin(np.arange(self.channels), good))
        if len(others):
            predicted[others] = self.spline.interpolate(good, others) @ data[good]
        return {"amplitude": amplitude, "flat": flat, "correlation": _correlation(data, predicted)}
