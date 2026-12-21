import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import parse_qs, urlparse

import numpy as np

KEEP_SECONDS = 30
DISPLAY_RATE = 1000.0
MAX_TRACES = 8


class Feed:
    def __init__(self, info, inlet, clock):
        self.name, self.kind, self.rate, self.uid = info.name, info.stype, info.sfreq, info.uid
        self.key = f"{info.name}|{info.source_id}"
        self.inlet, self.clock = inlet, clock
        self.group = info.source_id.split(":")[1] if info.source_id.count(":") else info.name
        full = inlet.get_sinfo()
        self.channels = list(full.get_channel_names() or [f"ch{i}" for i in range(info.n_channels)])[:MAX_TRACES]
        desc = full.desc
        period = desc.child_value("period_ticks") if self.kind == "Spikes" else ""
        self.period = int(period) if period else None
        self.watermark = None
        self.units = (desc.child_value("units") or "").split(",") if self.kind == "Spikes" else []
        self.decoded = None
        if self.kind == "Decoded":
            number = lambda key: float(desc.child_value(key)) if desc.child_value(key) else None
            self.decoded = {"target": f"{desc.child_value('target')}|{desc.child_value('target_source')}",
                            "decoder": desc.child_value("decoder"), "fit_until": number("fit_until"),
                            "replay_start": number("replay_start"), "offline_r2": number("offline_r2")}
        self.offset = inlet.time_correction(timeout=2.0)
        self.step = max(1, int(round(self.rate / DISPLAY_RATE))) if self.rate else 1
        self.seen = 0
        self.ended = False
        self.received = self.spikes = self.gaps = 0
        self.delays = deque()

    def pull(self, frames):
        if self.ended:
            return
        try:
            rows, stamps = self.inlet.pull_chunk(timeout=0.0)
        except Exception:
            self.ended = True
            return
        if not len(stamps):
            return
        now = self.clock()
        stamps = np.asarray(stamps) + self.offset
        rows = np.asarray(rows)
        backlog = self.received == 0
        self.received += len(stamps)
        delay = None if backlog else float(np.median(now - stamps)) * 1000
        if not backlog:
            self.delays.append((now, delay))
        frame = {"stream": self.key, "t": float(stamps[-1]), "delay": delay}
        if self.kind == "Spikes":
            spikes = rows[:, 0] != -1
            self.spikes += int(spikes.sum())
            for mark in rows[~spikes, 1].astype(np.int64):
                if self.watermark is not None and mark - self.watermark > self.period:
                    self.gaps += 1
                self.watermark = mark if self.watermark is None else max(self.watermark, mark)
            frame["spikes"] = [[int(u), round(float(s), 4)] for u, s in zip(rows[spikes, 0], stamps[spikes])]
        elif self.kind == "Markers":
            frame["events"] = [[str(r[0]), round(float(s), 4)] for r, s in zip(rows, stamps)]
        else:
            index = self.seen + np.arange(len(stamps))
            pick = index % self.step == 0
            self.seen += len(stamps)
            frame["times"] = np.round(stamps[pick], 6).tolist()
            frame["values"] = rows[pick][:, : len(self.channels)].T.astype(float).tolist()
        frames.append(frame)

    def stats(self, now):
        while self.delays and now - self.delays[0][0] > 5.0:
            self.delays.popleft()
        recent = [d for _, d in self.delays]
        return {"key": self.key, "uid": self.uid, "name": self.name, "decoded": self.decoded, "kind": self.kind, "ended": self.ended, "group": self.group, "rate": self.rate, "channels": self.channels,
                "units": len(self.units), "received": self.received, "spikes": self.spikes, "gaps": self.gaps,
                "delay median": float(np.median(recent)) if recent else None,
                "delay p99": float(np.percentile(recent, 99)) if recent else None}


class Hub:
    def __init__(self, prefix="", rescan=2.0):
        from mne_lsl.lsl import local_clock

        self.prefix, self.rescan, self.clock = prefix, rescan, local_clock
        self.feeds = {}
        self.errors = {}
        self.frames = deque()
        self.seq = 0
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.started = local_clock()

    def start(self):
        threading.Thread(target=self._scan, daemon=True).start()
        threading.Thread(target=self._pull, daemon=True).start()
        return self

    def stop(self):
        self.stopping.set()

    def _scan(self):
        from mne_lsl.lsl import StreamInlet, resolve_streams

        while not self.stopping.is_set():
            try:
                found = [i for i in resolve_streams(timeout=1.0)
                         if i.source_id.startswith("neuromirror:") and i.name.startswith(self.prefix)]
            except Exception as error:
                with self.lock:
                    self.errors["stream search"] = f"{type(error).__name__}: {error}"
                self.stopping.wait(self.rescan)
                continue
            keys = {f"{i.name}|{i.source_id}" for i in found}
            with self.lock:
                for key in set(self.errors) - keys:
                    del self.errors[key]
                for key in [k for k, feed in self.feeds.items() if feed.ended and k not in keys]:
                    del self.feeds[key]
            for info in found:
                key = f"{info.name}|{info.source_id}"
                with self.lock:
                    current = self.feeds.get(key)
                if current is not None and current.uid == info.uid and not current.ended:
                    continue
                try:
                    inlet = StreamInlet(info, max_buffered=KEEP_SECONDS, recover=False)
                    inlet.open_stream(timeout=5.0)
                    feed = Feed(info, inlet, self.clock)
                except Exception as error:
                    with self.lock:
                        self.errors[key] = f"{type(error).__name__}: {error}"
                    continue
                with self.lock:
                    self.feeds[key] = feed
                    self.errors.pop(key, None)
            self.stopping.wait(self.rescan)

    def _pull(self):
        from .realtime import quiet_gc

        with quiet_gc():
            self._pull_loop()

    def _pull_loop(self):
        while not self.stopping.is_set():
            with self.lock:
                feeds = list(self.feeds.values())
            pulled = []
            for feed in feeds:
                feed.pull(pulled)
            if pulled:
                now = self.clock()
                with self.lock:
                    for frame in pulled:
                        self.seq += 1
                        frame["seq"] = self.seq
                        self.frames.append(frame)
                    while self.frames and now - self.frames[0]["t"] > KEEP_SECONDS + 5:
                        self.frames.popleft()
            time.sleep(0.002)

    def snapshot(self, after=0):
        now = self.clock()
        with self.lock:
            frames = [f for f in self.frames if f["seq"] > after]
            streams = [feed.stats(now) for feed in self.feeds.values()]
            seq = self.seq
            errors = dict(self.errors)
        return {"now": now, "seq": seq, "streams": streams, "frames": frames, "errors": errors}


def handler(hub):
    page = files("neuromirror").joinpath("view.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                self._send(200, "text/html; charset=utf-8", page)
            elif url.path == "/data":
                after = int(parse_qs(url.query).get("after", ["0"])[0])
                self._send(200, "application/json", json.dumps(hub.snapshot(after)).encode())
            else:
                self._send(404, "text/plain", b"not found")

        def _send(self, code, kind, body):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Handler


def serve(prefix="", port=8765, host="127.0.0.1"):
    hub = Hub(prefix).start()
    server = ThreadingHTTPServer((host, port), handler(hub))
    return hub, server
