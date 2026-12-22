import time

import numpy as np

from .kinematics import Chain, KalmanFilter, RunningNormalizer, SilenceGuard, WienerFilter, r2
from .realtime import quiet_gc
from .session_replay import WATERMARK
from .spikes import LiveBinner, bin_counts

MODELS = {"wiener": lambda: WienerFilter(history=10, alpha=10.0), "kalman": KalmanFilter}
SCALE = 100.0
HALFLIFE = 3000


def binned_signal(signal, resolution, width, n_bins):
    ticks = np.floor(signal.timestamps() / resolution + 1e-6).astype(np.int64)
    k = ticks // width
    inside = (k >= 0) & (k < n_bins)
    values = signal.read()[inside]
    n = np.bincount(k[inside], minlength=n_bins)
    sums = np.column_stack([np.bincount(k[inside], weights=values[:, c], minlength=n_bins)
                            for c in range(values.shape[1])])
    with np.errstate(invalid="ignore", divide="ignore"):
        return sums / n[:, None]


def runs(ok):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(np.int8), [0]])))
    return list(zip(edges[::2], edges[1::2]))


def first_bin(first, watermark, period, width):
    if watermark - first <= period:
        return first
    return first + -(-(watermark - first) // width) * width


class LiveDecoder:
    def __init__(self, session, target="hand_vel", model="wiener", hardened=False, fit_until=None, width=0.02,
                 held_out="heldout"):
        spikes = session.spikes
        if spikes is None:
            raise ValueError("session has no spikes")
        if target not in session.signals:
            raise ValueError(f"no signal named {target}; this file has {', '.join(session.signals) or 'none'}")
        if model not in MODELS:
            raise ValueError(f"model must be one of {', '.join(MODELS)}")
        signal = session.signals[target]
        self.resolution = float(spikes.resolution)
        self.width = max(1, round(width / self.resolution))
        self.bin_seconds = self.width * self.resolution
        columns = spikes.columns
        self.keep = ~np.asarray(columns[held_out], dtype=bool) if held_out in columns \
            else np.ones(len(spikes.units), dtype=bool)
        self.units = list(spikes.units)
        ticks, units = spikes.merged()
        n_bins = (int(ticks[-1]) + 1) // self.width if len(ticks) else 0
        self.seconds = n_bins * self.bin_seconds
        self.fit_until = float(fit_until) if fit_until is not None else round(self.seconds * 2 / 3)
        cut = min(n_bins, int(self.fit_until / self.bin_seconds))
        inside = self.keep[units]
        counts = bin_counts(ticks[inside], (np.cumsum(self.keep) - 1)[units[inside]], int(self.keep.sum()),
                            self.width, 0, n_bins * self.width)
        targets = binned_signal(signal, self.resolution, self.width, n_bins) * SCALE
        finite = np.isfinite(targets).all(axis=1)
        pieces = [(a, b) for a, b in runs(finite[:cut]) if b - a >= 2]
        if not pieces:
            raise ValueError(f"no {target} samples before {self.fit_until:g} s to fit on")
        self.fit_bins = sum(b - a for a, b in pieces)
        rows = np.vstack([counts[a:b] for a, b in pieces])
        fit_targets = [targets[a:b] for a, b in pieces]
        if hardened:
            normalizer = RunningNormalizer(rows.mean(axis=0), rows.var(axis=0), HALFLIFE)
            normed = normalizer.run(counts[:cut])
            fitted = MODELS[model]().fit([normed[a:b] for a, b in pieces], fit_targets)
            self.chain = Chain(fitted, normalizer, SilenceGuard(rows.mean(axis=0)), gaps=True)
        else:
            self.chain = Chain(MODELS[model]().fit([counts[a:b] for a, b in pieces], fit_targets))
        self.key = model + ("-hardened" if hardened else "")
        self.target, self.columns, self.source = target, list(signal.columns), session.path.name
        unseen = finite & (np.arange(n_bins) >= cut)
        self.unseen_bins = int(unseen.sum())
        self.offline_r2 = r2(targets[unseen], self.chain.predict(counts)[unseen]) if self.unseen_bins > 1 else None

    def describe(self):
        score = f"{self.offline_r2:.3f}" if self.offline_r2 is not None else "n/a"
        return (f"{self.chain.name} for {self.target}, {self.bin_seconds * 1000:g} ms bins, "
                f"{int(self.keep.sum())} units; fit on {self.fit_bins:,} bins from 0-{self.fit_until:g} s; "
                f"offline R² on the {self.unseen_bins:,} bins after that: {score}")

    def stream(self, name="NeuroMirror", wait=600.0, idle=5.0, log=print, stop=None, every=5.0):
        from mne_lsl.lsl import StreamInfo, StreamInlet, StreamOutlet, local_clock, resolve_streams

        began = local_clock()
        found = []
        while not found:
            if stop is not None and stop.is_set():
                return None
            if local_clock() - began > wait:
                raise TimeoutError(f"no stream named {name}-spikes found within {wait:g} s")
            found = resolve_streams(timeout=1.0, name=f"{name}-spikes")
        info = found[0]
        inlet = StreamInlet(info, recover=False)
        inlet.open_stream(timeout=10.0)
        desc = inlet.get_sinfo(timeout=10.0).desc
        units = (desc.child_value("units") or "").split(",")
        if units != self.units:
            raise ValueError(f"{name}-spikes streams {len(units)} units that don't match the {len(self.units)} "
                             f"this decoder was fit on")
        if abs(float(desc.child_value("resolution")) - self.resolution) > 1e-12:
            raise ValueError(f"{name}-spikes ticks are {desc.child_value('resolution')} s, decoder expects "
                             f"{self.resolution!r}")
        first = int(desc.child_value("first_tick"))
        period = int(desc.child_value("period_ticks"))
        speed = float(desc.child_value("speed") or 1.0)
        offset = self.clock_offset = inlet.time_correction(timeout=5.0)
        group = info.source_id.split(":")[1] if info.source_id.count(":") >= 2 else self.source
        out = StreamInfo(f"{name}-decoded-{self.key}", "Decoded", len(self.columns), speed / self.bin_seconds,
                         "float64", f"neuromirror:{group}:decoded-{self.key}")
        out.set_channel_names(self.columns)
        for key, value in [("target", f"{name}-{self.target}"), ("target_source", f"neuromirror:{group}:{self.target}"),
                           ("decoder", self.chain.name),
                           ("bin_seconds", repr(self.bin_seconds)), ("fit_until", repr(self.fit_until)),
                           ("replay_start", repr(first * self.resolution)),
                           ("offline_r2", "" if self.offline_r2 is None else repr(self.offline_r2))]:
            out.desc.append_child_value(key, value)
        outlet = StreamOutlet(out)
        if first * self.resolution < self.fit_until:
            log(f"note: this replay starts at {first * self.resolution:g} s, inside the 0-{self.fit_until:g} s "
                f"the decoder was fit on. Replay with --start {self.fit_until:g} to see unseen data only.")
        log(f"decoding {name}-spikes, publishing {out.name}")
        remap = np.where(self.keep, np.cumsum(self.keep) - 1, -2)
        live = self.chain.live()
        binner, zero = None, None
        pending = np.empty((0, 2))
        totals = {"bins": 0, "incomplete": 0, "late": 0, "gaps": 0}
        compute = []
        opened = tick = local_clock()
        last = None
        with quiet_gc():
            while stop is None or not stop.is_set():
                try:
                    rows, stamps = inlet.pull_chunk(timeout=0.0)
                except Exception:
                    break
                now = local_clock()
                if now - tick >= every and binner is not None:
                    times = np.array(compute) * 1000 if compute else np.zeros(1)
                    log(f"{totals['bins']:,} bins decoded ({binner.done * self.bin_seconds:,.0f} s of data), "
                        f"{totals['incomplete']} incomplete from lost packets, "
                        f"decode time median {np.median(times):.2f} ms, max {times.max():.2f} ms")
                    compute, tick = [], now
                if not len(stamps):
                    if last is not None and now - last > idle:
                        break
                    if last is None and now - opened > wait:
                        raise TimeoutError(f"no spikes arrived on {name}-spikes within {wait:g} s")
                    time.sleep(0.0002)
                    continue
                last = now
                rows, stamps = np.array(rows, copy=True), np.asarray(stamps)
                nominal = float(np.min(stamps - (rows[:, 1] - first) * self.resolution / speed))
                zero = nominal if zero is None else min(zero, nominal)
                if binner is None:
                    rows = pending = np.vstack([pending, rows])
                    marks = rows[rows[:, 0] == WATERMARK, 1]
                    if not len(marks):
                        continue
                    start = first_bin(first, int(marks[0]), period, self.width)
                    if start != first:
                        log(f"joined a replay already running; decoding from {start * self.resolution:g} s")
                    binner = LiveBinner(int(self.keep.sum()), self.width, start, period)
                    rows = rows[(rows[:, 0] == WATERMARK) | (rows[:, 1] >= start)]
                spikes = rows[:, 0] != WATERMARK
                rows[spikes, 0] = remap[rows[spikes, 0].astype(int)]
                rows = rows[rows[:, 0] != -2]
                before = binner.done
                for k, counts in enumerate(binner.push(rows), start=before):
                    y = live.step(counts) if binner.complete[k] else live.missing(counts)
                    end = binner.first + (k + 1) * self.width
                    outlet.push_sample(y / SCALE, timestamp=zero + offset + (end - first) * self.resolution / speed)
                    totals["bins"] += 1
                    totals["incomplete"] += not binner.complete[k]
                    compute.append(local_clock() - now)
        if binner is not None:
            totals["late"], totals["gaps"] = binner.late, len(binner.gaps)
        del inlet
        time.sleep(0.5)
        del outlet
        return totals
