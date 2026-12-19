import time

import numpy as np

from .realtime import quiet_gc
from .session_replay import WATERMARK


def bin_counts(ticks, units, n_units, width, first, last):
    n_bins = (last - first) // width
    keep = (ticks >= first) & (ticks < first + n_bins * width)
    counts = np.zeros((n_bins, n_units))
    np.add.at(counts, ((ticks[keep] - first) // width, units[keep]), 1.0)
    return counts


def without_lost(ticks, units, lost, first, period):
    k = (ticks - first) // period
    inside = (k >= 0) & (k < len(lost))
    keep = ~inside | ~lost[np.clip(k, 0, len(lost) - 1)]
    return ticks[keep], units[keep]


def incomplete_bins(lost, first, period, width, n_bins):
    out = np.zeros(n_bins, dtype=bool)
    for k in np.flatnonzero(lost):
        lo, hi = first + k * period, first + (k + 1) * period
        out[(lo - first) // width : min(n_bins, (hi - 1 - first) // width + 1)] = True
    return out


class LiveBinner:
    def __init__(self, n_units, width, first, period=None):
        self.n_units, self.width, self.first, self.period = n_units, width, first, period
        self.done = 0
        self.watermark = first
        self.late = 0
        self.complete = []
        self.gaps = []
        self._open = {}
        self._incomplete = set()

    def push(self, rows):
        out = []
        for unit, tick in np.asarray(rows, dtype=float).reshape(-1, 2):
            unit, tick = int(unit), int(tick)
            if unit == WATERMARK:
                if self.period is not None and tick - self.watermark > self.period:
                    lo, hi = self.watermark, tick - self.period
                    self.gaps.append((lo, hi))
                    self._incomplete.update(range((lo - self.first) // self.width,
                                                  (hi - 1 - self.first) // self.width + 1))
                self.watermark = max(self.watermark, tick)
                ready = (self.watermark - self.first) // self.width
                for k in range(self.done, ready):
                    out.append(self._open.pop(k, np.zeros(self.n_units)))
                    self.complete.append(k not in self._incomplete)
                    self._incomplete.discard(k)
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


def decode_live(name, models, keep, width, timeout=30.0, idle=3.0):
    from mne_lsl.lsl import local_clock

    from .session_replay import _inlet

    inlet = _inlet(f"{name}-spikes", timeout)
    desc = inlet.get_sinfo(timeout=timeout).desc
    first = int(desc.child_value("first_tick"))
    period = desc.child_value("period_ticks")
    keep = np.asarray(keep, dtype=bool)
    remap = np.where(keep, np.cumsum(keep) - 1, -2)
    binner = LiveBinner(int(keep.sum()), width, first, int(period) if period else None)
    steppers = [model.live() for model in models]
    predictions = [[] for _ in models]
    timing = []
    last = None
    with quiet_gc():
        opened = local_clock()
        while True:
            rows, stamps = inlet.pull_chunk(timeout=0.0)
            arrived = local_clock()
            if not len(stamps):
                if last is not None and arrived - last > idle:
                    break
                if last is None and arrived - opened > timeout:
                    raise TimeoutError(f"no spikes arrived on {name}-spikes within {timeout} s")
                time.sleep(0.0002)
                continue
            last = arrived
            rows = np.array(rows, copy=True)
            spikes = rows[:, 0] != WATERMARK
            rows[spikes, 0] = remap[rows[spikes, 0].astype(int)]
            rows = rows[rows[:, 0] != -2]
            before = binner.done
            for k, counts in enumerate(binner.push(rows), start=before):
                for stepper, out in zip(steppers, predictions):
                    out.append(stepper.step(counts) if binner.complete[k] else
                               getattr(stepper, "missing", stepper.step)(counts))
                closing = stamps[-1] if rows[-1, 0] == WATERMARK else np.nan
                timing.append((closing, arrived, local_clock()))
    del inlet
    return [np.array(p) for p in predictions], np.array(timing).reshape(-1, 3), binner
