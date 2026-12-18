from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

GRIDS = [Fraction(1, 10**k) for k in range(0, 7)] + [Fraction(1, 30000), Fraction(1, 40000)]
ON_GRID = 1e-9


class SessionError(Exception):
    pass


@dataclass
class Spikes:
    units: list[str]
    ticks: list[np.ndarray]
    resolution: Fraction
    columns: dict = field(default_factory=dict)

    def times(self, unit):
        return self.ticks[unit] * float(self.resolution)

    @property
    def count(self):
        return int(sum(len(t) for t in self.ticks))

    def merged(self):
        units = np.concatenate([np.full(len(t), i, dtype=np.int64) for i, t in enumerate(self.ticks)])
        ticks = np.concatenate(self.ticks)
        order = np.lexsort((units, ticks))
        return ticks[order], units[order]


@dataclass
class Signal:
    name: str
    path: str
    rate: float | None
    start: float
    unit: str | None
    columns: list[str]
    _data: object = field(default=None, repr=False)
    _timestamps: object = field(default=None, repr=False)
    _conversion: float = 1.0

    @property
    def n_samples(self):
        return len(self._data)

    def read(self, start=0, stop=None):
        data = np.asarray(self._data[start:stop], dtype=float) * self._conversion
        return data.reshape(len(data), -1)

    def timestamps(self, start=0, stop=None):
        if self._timestamps is not None:
            return np.asarray(self._timestamps[start:stop], dtype=float)
        stop = self.n_samples if stop is None else stop
        return self.start + np.arange(start, stop) / self.rate


@dataclass
class Session:
    path: Path
    description: str
    spikes: Spikes | None
    signals: dict[str, Signal]
    trials: dict[str, np.ndarray]
    issues: list[str] = field(default_factory=list)
    _io: object = field(default=None, repr=False)

    def close(self):
        if self._io is not None:
            self._io.close()
            self._io = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def finest_grid(times):
    if len(times) == 0:
        return GRIDS[3]
    for grid in GRIDS:
        scaled = times / float(grid)
        if np.max(np.abs(scaled - np.round(scaled))) * float(grid) < ON_GRID:
            return grid
    return None


def to_ticks(times, grid):
    return np.round(np.asarray(times, dtype=float) / float(grid)).astype(np.int64)


def _spikes(units, issues):
    if units is None or len(units) == 0:
        return None
    names = [str(i) for i in units.id[:]]
    times = [np.asarray(units.get_unit_spike_times(i), dtype=float) for i in range(len(names))]
    every = np.concatenate(times) if times else np.empty(0)
    grid = finest_grid(every)
    if grid is None:
        grid = Fraction(1, 10**6)
        error = np.max(np.abs(every - np.round(every / 1e-6) * 1e-6))
        issues.append(f"spike times are on no common grid; rounded to 1 us (largest change {error:.2e} s)")
    ticks = []
    for name, t in zip(names, times):
        tick = to_ticks(t, grid)
        if np.any(np.diff(tick) < 0):
            issues.append(f"unit {name}: spike times out of order; sorted")
            tick = np.sort(tick)
        if np.any(np.diff(tick) == 0):
            issues.append(f"unit {name}: {int(np.sum(np.diff(tick) == 0))} duplicate spike times")
        ticks.append(tick)
    empty = [n for n, t in zip(names, ticks) if len(t) == 0]
    if empty:
        issues.append(f"{len(empty)} units have no spikes: {', '.join(empty)}")
    columns = {}
    for column in units.colnames:
        if column in ("spike_times", "obs_intervals", "electrodes", "waveform_mean", "waveform_sd"):
            continue
        values = units[column][:]
        try:
            columns[column] = np.asarray(values)
        except (TypeError, ValueError):
            continue
    return Spikes(names, ticks, grid, columns)


def _walk(container, prefix=""):
    from pynwb.base import TimeSeries

    if isinstance(container, TimeSeries):
        yield prefix, container
        return
    children = getattr(container, "children", ())
    for child in children:
        yield from _walk(child, f"{prefix}/{child.name}" if prefix else child.name)


def _signal(path, series, issues):
    data = series.data
    if data is None or len(data) == 0:
        issues.append(f"{path}: empty, skipped")
        return None
    width = 1 if len(data.shape) == 1 else int(np.prod(data.shape[1:]))
    columns = [f"{series.name}_{i}" for i in range(width)] if width > 1 else [series.name]
    conversion = float(series.conversion) if series.conversion else 1.0
    if series.timestamps is not None:
        stamps = np.asarray(series.timestamps[:], dtype=float)
        steps = np.diff(stamps)
        if np.any(steps <= 0):
            issues.append(f"{path}: timestamps not increasing; kept as irregular")
            return Signal(series.name, path, None, float(stamps[0]), series.unit, columns, data, stamps,
                          conversion)
        step = float(np.median(steps))
        regular = np.max(np.abs(steps - step)) < 1e-6 * step + 1e-9
        if regular:
            return Signal(series.name, path, 1.0 / step, float(stamps[0]), series.unit, columns, data,
                          None, conversion)
        issues.append(f"{path}: irregular timestamps (steps {steps.min():.6g}-{steps.max():.6g} s)")
        return Signal(series.name, path, None, float(stamps[0]), series.unit, columns, data, stamps,
                      conversion)
    return Signal(series.name, path, float(series.rate), float(series.starting_time or 0.0), series.unit,
                  columns, data, None, conversion)


def _trials(table):
    if table is None:
        return {}
    out = {}
    for column in table.colnames:
        values = table[column][:]
        try:
            array = np.asarray(values)
        except (TypeError, ValueError):
            continue
        if array.dtype == object:
            array = array.astype(str)
        out[column] = array
    return out


def open_session(path):
    from pynwb import NWBHDF5IO

    path = Path(path)
    if not path.exists():
        raise SessionError(f"no such file: {path}")
    io = NWBHDF5IO(str(path), "r")
    nwb = io.read()
    issues = []
    spikes = _spikes(nwb.units, issues)
    signals = {}
    sources = [("acquisition", c) for c in nwb.acquisition.values()]
    sources += [(f"processing/{m.name}", c) for m in nwb.processing.values() for c in m.data_interfaces.values()]
    for root, container in sources:
        for inner, series in _walk(container, container.name):
            path_name = f"{root}/{inner}"
            signal = _signal(path_name, series, issues)
            if signal is None:
                continue
            if series.name in signals:
                signal.name = path_name
            signals[signal.name] = signal
    trials = _trials(nwb.trials)
    if spikes is None and not signals:
        io.close()
        raise SessionError(f"{path.name}: no spikes and no time series found")
    return Session(path, nwb.session_description or "", spikes, signals, trials, issues, io)
