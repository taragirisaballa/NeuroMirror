import threading
import time
from dataclasses import dataclass, field

import numpy as np
from mne_lsl.lsl import StreamInfo, StreamInlet, StreamOutlet, local_clock, resolve_streams

from .clock import wait_until
from .realtime import promote_current_thread, quiet_gc

WATERMARK = -1


def trial_events(trials):
    events = []
    names = [c for c in trials if c.endswith("_time")]
    for column in names:
        for i, onset in enumerate(trials[column]):
            if np.isfinite(onset):
                events.append((float(onset), f"trial {i} {column[:-5]}"))
    return sorted(events)


class SessionReplay:
    def __init__(self, session, signals=(), speed=1.0, period=0.01, start=0.0, stop=None,
                 name="NeuroMirror", events=True, linger=1.0, start_delay=1.0, realtime=True, network=None):
        spikes = session.spikes
        if spikes is None:
            raise ValueError("session has no spikes")
        self.session, self.speed, self.name, self.network = session, speed, name, network
        self.linger, self.start_delay, self.realtime = linger, start_delay, realtime
        self.resolution = float(spikes.resolution)
        self.period = max(1, round(period / self.resolution))
        for name_ in signals:
            if session.signals[name_].rate is None:
                raise ValueError(f"{name_} has irregular timestamps; only regular signals are streamed")
        ticks, units = spikes.merged()
        if stop is None:
            stop = max([float(ticks[-1] + 1) * self.resolution if len(ticks) else 0.0]
                       + [s.timestamps(s.n_samples - 1, s.n_samples)[0] + 1.0 / s.rate
                          for s in map(session.signals.get, signals)])
        self.first = round(start / self.resolution)
        self.last = round(stop / self.resolution)
        keep = (ticks >= self.first) & (ticks < self.last)
        self.ticks, self.units = ticks[keep], units[keep]
        self.signals = {}
        for name_ in signals:
            signal = session.signals[name_]
            stamps = signal.timestamps()
            inside = np.flatnonzero((stamps >= start) & (stamps < stop))
            lo, hi = (int(inside[0]), int(inside[-1]) + 1) if len(inside) else (0, 0)
            self.signals[name_] = (signal, signal.read(lo, hi), stamps[lo:hi])
        self.events = [e for e in trial_events(session.trials) if start <= e[0] < stop] if events else []
        if network is not None and len(network.lost) < self.n_periods:
            raise ValueError(f"network covers {len(network.lost)} periods, replay has {self.n_periods}")
        self.state, self.error, self.log = "ready", None, None
        self._stop = threading.Event()
        self._thread = None

    @property
    def n_periods(self):
        return -(-(self.last - self.first) // self.period)

    @property
    def period_seconds(self):
        return self.period * self.resolution

    def due(self, seconds):
        return self._clock + (np.asarray(seconds) - self.first * self.resolution) / self.speed

    def run(self, wait_for_receiver=30.0):
        self.start(wait_for_receiver)
        self.join()

    def start(self, wait_for_receiver=30.0):
        self._thread = threading.Thread(target=self._run, args=(wait_for_receiver,))
        self._thread.start()
        while self.state == "ready":
            time.sleep(0.001)

    def join(self, timeout=None):
        if self._thread is not None:
            self._thread.join(timeout)
        if self.error is not None:
            raise self.error

    def stop(self):
        self._stop.set()

    def _outlets(self):
        spikes = StreamInfo(f"{self.name}-spikes", "Spikes", 2, 0.0, "float64",
                            f"neuromirror:{self.session.path.name}:spikes")
        spikes.set_channel_names(["unit", "tick"])
        desc = spikes.desc
        desc.append_child_value("source", str(self.session.path))
        desc.append_child_value("resolution", repr(self.resolution))
        desc.append_child_value("period_ticks", str(self.period))
        desc.append_child_value("first_tick", str(self.first))
        desc.append_child_value("speed", str(self.speed))
        desc.append_child_value("units", ",".join(self.session.spikes.units))
        desc.append_child_value("signals", ",".join(self.signals) or "none")
        desc.append_child_value("events_stream", f"{self.name}-events" if self.events else "none")
        if self.network is not None:
            entry = desc.append_child("network")
            for key, value in self.network.describe().items():
                entry.append_child_value(key, str(value))
        issues = desc.append_child("issues")
        for issue in self.session.issues:
            issues.append_child_value("issue", issue)
        outlets = {"spikes": StreamOutlet(spikes)}
        for name, (signal, _, _) in self.signals.items():
            info = StreamInfo(f"{self.name}-{name}", "Behavior", len(signal.columns), signal.rate * self.speed,
                              "float64", f"neuromirror:{self.session.path.name}:{name}")
            info.set_channel_names(signal.columns)
            outlets[name] = StreamOutlet(info)
        if self.events:
            outlets["events"] = StreamOutlet(StreamInfo(f"{self.name}-events", "Markers", 1, 0.0, "string",
                                                        f"neuromirror:{self.session.path.name}:events"))
        return outlets

    def _run(self, wait_for_receiver):
        try:
            outlets = self._outlets()
            self.state = "waiting"
            if wait_for_receiver is not None:
                for outlet in outlets.values():
                    if not outlet.wait_for_consumers(wait_for_receiver):
                        raise TimeoutError(f"no receiver connected within {wait_for_receiver} s")
                time.sleep(self.start_delay)
            with quiet_gc():
                self.state = "running"
                self.log = self._send(outlets)
            self.state = "stopped" if self._stop.is_set() else "finished"
            time.sleep(self.linger)
        except Exception as error:
            self.error = error
            self.state = "error"

    def _send(self, outlets):
        seconds = self.period * self.resolution / self.speed
        if self.realtime:
            promote_current_thread(seconds, min(0.002, seconds / 2), seconds)
        self._clock = local_clock()
        spike_at = 0
        signal_at = {name: 0 for name in self.signals}
        event_at = 0
        log = []
        for lo in range(self.first, self.last, self.period):
            if self._stop.is_set():
                break
            hi = min(lo + self.period, self.last)
            end = hi * self.resolution
            k = (lo - self.first) // self.period
            deadline = float(self.due(end))
            if self.network is not None:
                held = self.first * self.resolution + self.network.release(k) + self.period_seconds
                deadline = max(deadline, float(self.due(held)))
            wait_until(deadline, local_clock)
            sent = local_clock()
            stop = spike_at + int(np.searchsorted(self.ticks[spike_at:], hi))
            if self.network is None or not self.network.lost[k]:
                rows = np.empty((stop - spike_at + 1, 2))
                rows[:-1, 0], rows[:-1, 1] = self.units[spike_at:stop], self.ticks[spike_at:stop]
                rows[-1] = (WATERMARK, hi)
                stamps = np.append(self.due(self.ticks[spike_at:stop] * self.resolution), deadline)
                if len(rows) == 1:
                    outlets["spikes"].push_sample(rows[0], timestamp=deadline)
                else:
                    outlets["spikes"].push_chunk(rows, timestamp=stamps)
            spike_at = stop
            for name, (_, data, times) in self.signals.items():
                first = signal_at[name]
                last = first + int(np.searchsorted(times[first:], end))
                if last > first:
                    outlets[name].push_chunk(np.ascontiguousarray(data[first:last]),
                                             timestamp=self.due(times[first:last]))
                signal_at[name] = last
            while event_at < len(self.events) and self.events[event_at][0] < end:
                onset, label = self.events[event_at]
                outlets["events"].push_sample([label], timestamp=float(self.due(onset)))
                event_at += 1
            log.append((lo, hi, deadline, sent))
        return np.array(log, dtype=float).reshape(-1, 4)


@dataclass
class ReceivedSession:
    spikes: np.ndarray
    spike_stamps: np.ndarray
    arrivals: np.ndarray
    resolution: float
    period: int
    first: int
    units: list
    signals: dict = field(default_factory=dict)
    events: list = field(default_factory=list)


def _inlet(name, timeout):
    found = resolve_streams(timeout=timeout, name=name)
    if not found:
        raise TimeoutError(f"no stream named {name} found")
    inlet = StreamInlet(found[0])
    inlet.open_stream(timeout=timeout)
    return inlet


def receive_session(name="NeuroMirror", timeout=30.0, idle=3.0):
    spikes = _inlet(f"{name}-spikes", timeout)
    info = spikes.get_sinfo(timeout=timeout)
    desc = info.desc
    signal_names = [s for s in desc.child_value("signals").split(",") if s and s != "none"]
    inlets = {"spikes": spikes}
    for signal in signal_names:
        inlets[signal] = _inlet(f"{name}-{signal}", timeout)
    if desc.child_value("events_stream") not in ("", "none"):
        inlets["events"] = _inlet(desc.child_value("events_stream"), timeout)
    pulled = {key: ([], [], []) for key in inlets}
    last = None
    while True:
        got = False
        for key, inlet in inlets.items():
            chunk, stamps = inlet.pull_chunk(timeout=0.0)
            now = local_clock()
            if len(stamps):
                data, times, arrivals = pulled[key]
                data.append(np.array(chunk, copy=True) if key != "events" else [c[0] for c in chunk])
                times.append(np.array(stamps, copy=True))
                arrivals.append(np.full(len(stamps), now))
                got = True
        if got:
            last = now
        elif last is not None and now - last > idle:
            break
        else:
            time.sleep(0.0005)
    del inlets

    def joined(key, width):
        data, times, arrivals = pulled[key]
        if not data:
            return np.empty((0, width)), np.empty(0), np.empty(0)
        return np.vstack(data), np.concatenate(times), np.concatenate(arrivals)

    rows, stamps, arrivals = joined("spikes", 2)
    signals = {s: joined(s, 1)[:2] for s in signal_names}
    events = []
    if "events" in pulled:
        for labels, times in zip(pulled["events"][0], pulled["events"][1]):
            events += list(zip(times.tolist(), labels))
    return ReceivedSession(rows, stamps, arrivals, float(desc.child_value("resolution")),
                           int(desc.child_value("period_ticks")), int(desc.child_value("first_tick")),
                           desc.child_value("units").split(","), signals, events)


def compare_session(replay, received):
    rows = received.spikes
    spikes = rows[rows[:, 0] != WATERMARK]
    marks = rows[rows[:, 0] == WATERMARK, 1].astype(np.int64)
    expected_marks = np.arange(replay.first + replay.period, replay.last + replay.period, replay.period)
    expected_marks[-1] = min(expected_marks[-1], replay.last)
    result = {
        "spikes sent": int(len(replay.ticks)),
        "spikes received": int(len(spikes)),
        "spikes identical": bool(len(spikes) == len(replay.ticks)
                                 and np.array_equal(spikes[:, 0].astype(np.int64), replay.units)
                                 and np.array_equal(spikes[:, 1].astype(np.int64), replay.ticks)),
        "watermarks contiguous": bool(np.array_equal(marks, expected_marks[: len(marks)])
                                      and len(marks) == len(expected_marks)),
        "events identical": [label for _, label in received.events] == [label for _, label in replay.events],
    }
    for name, (_, data, _) in replay.signals.items():
        got = received.signals[name][0]
        result[f"{name} identical"] = bool(got.shape == data.shape and np.array_equal(got, data))
    return result
