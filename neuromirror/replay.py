import math
import queue
import threading
import time
from dataclasses import dataclass

import numpy as np
from mne_lsl.lsl import StreamInfo, StreamOutlet, local_clock

from .clock import Schedule, chunks, wait_until
from .realtime import promote_current_thread, quiet_gc


class ReplayError(Exception):
    pass


@dataclass
class RunLog:
    starts: np.ndarray
    stops: np.ndarray
    due: np.ndarray
    sent: np.ndarray

    @property
    def lateness(self):
        return self.sent - self.due


class Replay:
    def __init__(
        self,
        recording,
        chunk_size=10,
        speed=1.0,
        name="NeuroMirror",
        events=True,
        read_ahead=1.0,
        linger=1.0,
        start_delay=1.0,
        realtime=True,
        scenarios=(),
        network=None,
    ):
        self.recording = recording
        self.chunk_size = chunk_size
        self.speed = speed
        self.name = name
        self.schedule = Schedule(recording.sampling_rate, speed)
        self.events = []
        if events:
            self.events = sorted(
                (e for e in recording.events if 0 <= e.onset < recording.duration),
                key=lambda e: e.onset,
            )
        self.queue_size = max(
            1, math.ceil(read_ahead * recording.sampling_rate / chunk_size)
        )
        self.linger = linger
        self.start_delay = start_delay
        self.realtime = realtime
        self.scenarios = list(scenarios)
        self.network = network
        self.realtime_active = False
        self.block_size = chunk_size * max(1, round(recording.sampling_rate / chunk_size))
        self.state = "ready"
        self.log = None
        self.error = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._running = threading.Event()
        self._running.set()
        self._thread = None

    def run(self, wait_for_receiver=30.0):
        self.start(wait_for_receiver)
        return self.join()

    def start(self, wait_for_receiver=30.0):
        if self._thread is not None:
            raise ReplayError("replay already started")
        self._thread = threading.Thread(
            target=self._run, args=(wait_for_receiver,), daemon=True
        )
        self._thread.start()

    def join(self, timeout=None):
        self._thread.join(timeout)
        if self.error is not None:
            raise self.error
        return self.log

    def pause(self):
        with self._lock:
            if self.state == "running":
                self.schedule.pause(local_clock())
                self._running.clear()
                self.state = "paused"

    def resume(self):
        with self._lock:
            if self.state == "paused":
                self.schedule.resume(local_clock())
                self._running.set()
                self.state = "running"

    def stop(self):
        self._stop.set()
        self._running.set()

    def _run(self, wait_for_receiver):
        reader = None
        try:
            outlets = self._outlets()
            self.state = "waiting"
            if wait_for_receiver is not None:
                for outlet in outlets:
                    if not outlet.wait_for_consumers(wait_for_receiver):
                        raise ReplayError(
                            f"no receiver connected within {wait_for_receiver} s"
                        )
                time.sleep(self.start_delay)
            with quiet_gc():
                buffer = queue.Queue(self.queue_size)
                reader = threading.Thread(target=self._read_ahead, args=(buffer,))
                reader.start()
                with self._lock:
                    self.schedule.start(local_clock())
                    self.state = "running"
                self.log = self._send(buffer, outlets)
            self.state = "stopped" if self._stop.is_set() else "finished"
            time.sleep(self.linger)
        except Exception as error:
            self.error = error
            self.state = "error"
        finally:
            self._stop.set()
            if reader is not None:
                reader.join()

    def _outlets(self):
        recording = self.recording
        info = StreamInfo(
            self.name,
            "EEG",
            len(recording.channels),
            recording.sampling_rate * self.speed,
            "float64",
            f"neuromirror:{recording.path.name}",
        )
        info.set_channel_names([c.name for c in recording.channels])
        info.set_channel_types([c.type for c in recording.channels])
        info.set_channel_units(
            ["volts" if unit == "V" else "none" for unit in recording.data_units()]
        )
        desc = info.desc
        desc.append_child_value("source", str(recording.path))
        desc.append_child_value("source_sampling_rate", str(recording.sampling_rate))
        desc.append_child_value("speed", str(self.speed))
        desc.append_child_value("reference", recording.reference or "unknown")
        desc.append_child_value(
            "line_frequency", str(recording.line_frequency or "unknown")
        )
        desc.append_child_value(
            "events_stream", f"{self.name}-events" if self.events else "none"
        )
        applied = desc.append_child("scenarios")
        for scenario in self.scenarios:
            entry = applied.append_child("scenario")
            for key, value in scenario.describe().items():
                entry.append_child_value(key, str(value))
        if self.network is not None:
            entry = desc.append_child("network")
            for key, value in self.network.describe().items():
                entry.append_child_value(key, str(value))
        issues = desc.append_child("issues")
        for issue in recording.issues:
            issues.append_child_value("issue", issue)
        outlets = [StreamOutlet(info)]
        if self.events:
            markers = StreamInfo(
                f"{self.name}-events",
                "Markers",
                1,
                0.0,
                "string",
                f"neuromirror:{recording.path.name}:events",
            )
            outlets.append(StreamOutlet(markers))
        return outlets

    def _read_ahead(self, buffer):
        try:
            if self.realtime:
                period = self.block_size / (self.recording.sampling_rate * self.speed)
                promote_current_thread(period, min(0.005, period / 2), period)
            for first, last in chunks(self.recording.n_samples, self.block_size):
                block = self.recording.read(first, last)
                for scenario in self.scenarios:
                    block = scenario.transform(block, first)
                block = block.T
                for start, stop in chunks(last - first, self.chunk_size):
                    data = np.ascontiguousarray(block[start:stop])
                    if not self._put(buffer, (first + start, first + stop, data)):
                        return
            self._put(buffer, None)
        except Exception as error:
            self._put(buffer, error)

    def _put(self, buffer, item):
        while not self._stop.is_set():
            try:
                buffer.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _send(self, buffer, outlets):
        rate = self.recording.sampling_rate
        if self.realtime:
            period = self.chunk_size / (rate * self.speed)
            self.realtime_active = promote_current_thread(period, min(0.002, period / 2), period)
        onsets = [event.onset * rate for event in self.events]
        next_event = 0
        log = []
        while not self._stop.is_set():
            item = buffer.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            start, stop, data = item
            while not self._running.wait(0.05):
                pass
            if self._stop.is_set():
                break
            release = stop - 1
            if self.network is not None:
                release = max(release, self.network.release(stop - 1) * rate)
            with self._lock:
                deadline = float(self.schedule.due(release))
                stamps = self.schedule.due(np.arange(start, stop))
            wait_until(deadline, local_clock)
            sent = local_clock()
            if self.network is not None:
                keep = self.network.keep(start, stop)
                data, stamps = data[keep], stamps[keep]
            if len(stamps):
                outlets[0].push_chunk(np.ascontiguousarray(data), timestamp=stamps)
            while next_event < len(onsets) and onsets[next_event] <= stop - 1:
                with self._lock:
                    stamp = float(self.schedule.due(onsets[next_event]))
                outlets[1].push_sample(
                    [self.events[next_event].label], timestamp=stamp
                )
                next_event += 1
            log.append((start, stop, deadline, sent))
        rows = np.array(log, dtype=float).reshape(-1, 4)
        return RunLog(
            rows[:, 0].astype(int), rows[:, 1].astype(int), rows[:, 2], rows[:, 3]
        )
