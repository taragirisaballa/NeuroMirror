import time
from dataclasses import dataclass, field

import numpy as np
from mne_lsl.lsl import StreamInlet, local_clock, resolve_streams


@dataclass
class Received:
    data: np.ndarray
    timestamps: np.ndarray
    arrivals: np.ndarray
    channel_names: list
    sampling_rate: float
    events: list = field(default_factory=list)


def receive(name="NeuroMirror", timeout=30.0, idle=3.0, events=True):
    inlets = [_open(name, timeout)]
    info = inlets[0].get_sinfo(timeout=timeout)
    events_name = info.desc.child_value("events_stream")
    events = events and events_name not in ("", "none")
    if events:
        inlets.append(_open(events_name, timeout))
    data, stamps, arrivals, markers = [], [], [], []
    last = None
    while True:
        got = False
        chunk, ts = inlets[0].pull_chunk(timeout=0.0)
        now = local_clock()
        if ts.size:
            data.append(np.array(chunk, copy=True))
            stamps.append(np.array(ts, copy=True))
            arrivals.append(np.full(ts.size, now))
            got = True
        if events:
            labels, ts = inlets[1].pull_chunk(timeout=0.0)
            now = local_clock()
            for label, stamp in zip(labels, ts):
                markers.append((float(stamp), now, label[0]))
                got = True
        if got:
            last = now
        elif last is not None and now - last > idle:
            break
        else:
            time.sleep(0.0005)
    for inlet in inlets:
        inlet.close_stream()
    n_channels = info.n_channels
    return Received(
        np.vstack(data) if data else np.empty((0, n_channels)),
        np.concatenate(stamps) if stamps else np.empty(0),
        np.concatenate(arrivals) if arrivals else np.empty(0),
        info.get_channel_names(),
        info.sfreq,
        markers,
    )


def compare(recording, received):
    expected = int(recording.n_samples)
    count = int(received.timestamps.size)
    report = {"expected": expected, "received": count}
    truth = recording.read(0, expected).T
    report["values_exact"] = count == expected and bool(
        np.array_equal(received.data, truth)
    )
    report["names_match"] = received.channel_names == [
        c.name for c in recording.channels
    ]
    steps = np.diff(received.timestamps)
    period = 1.0 / received.sampling_rate
    report["timestamp_gaps"] = int(np.sum(np.abs(steps - period) > 1e-6))
    delay = (received.arrivals - received.timestamps) * 1e3
    report["early_samples"] = int(np.sum(delay < 0))
    if count:
        report["delay_ms"] = {
            "median": float(np.median(delay)),
            "p95": float(np.percentile(delay, 95)),
            "max": float(delay.max()),
        }
    event_delay = [arrival - stamp for stamp, arrival, _ in received.events]
    report["events_received"] = len(received.events)
    report["early_events"] = int(sum(d < 0 for d in event_delay))
    return report


def _open(name, timeout):
    found = resolve_streams(timeout=timeout, name=name)
    if not found:
        raise TimeoutError(f"no stream named {name} found")
    inlet = StreamInlet(found[0])
    inlet.open_stream(timeout=timeout)
    return inlet
