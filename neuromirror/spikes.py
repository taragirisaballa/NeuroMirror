import numpy as np

from .session_replay import WATERMARK


def bin_counts(ticks, units, n_units, width, first, last):
    n_bins = (last - first) // width
    keep = (ticks >= first) & (ticks < first + n_bins * width)
    counts = np.zeros((n_bins, n_units))
    np.add.at(counts, ((ticks[keep] - first) // width, units[keep]), 1.0)
    return counts


class LiveBinner:
    def __init__(self, n_units, width, first):
        self.n_units, self.width, self.first = n_units, width, first
        self.done = 0
        self.watermark = first
        self.late = 0
        self._open = {}

    def push(self, rows):
        out = []
        for unit, tick in np.asarray(rows, dtype=float).reshape(-1, 2):
            unit, tick = int(unit), int(tick)
            if unit == WATERMARK:
                self.watermark = max(self.watermark, tick)
                ready = (self.watermark - self.first) // self.width
                for k in range(self.done, ready):
                    out.append(self._open.pop(k, np.zeros(self.n_units)))
                self.done = max(self.done, ready)
                continue
            k = (tick - self.first) // self.width
            if k < self.done or tick < self.first:
                self.late += 1
                continue
            if k not in self._open:
                self._open[k] = np.zeros(self.n_units)
            self._open[k][unit] += 1.0
        return np.array(out).reshape(-1, self.n_units)
