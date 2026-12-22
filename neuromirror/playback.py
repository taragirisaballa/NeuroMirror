import time
from collections import deque

import numpy as np

from neuromirror import mc_rtt
from neuromirror.kinematics import Chain, RunningNormalizer, SilenceGuard, r2
from neuromirror.live_decoder import HALFLIFE
from neuromirror.loop_faults import DeadUnits, FaultSet, ranked_units
from neuromirror.simulator import DT, FAULT_LABELS, FAULTS, MODELS, WARM_BINS, check
from neuromirror.tasks import GridTask

FIT_FRACTION = 2 / 3
R2_WINDOW_S = 30
REPLAY_DECODERS = ("wiener", "kalman")
SOURCES = ("recording", "simulator")
GRID = {"n": 8, "spacing": 0.015, "center": (0.0, 0.06)}


def runs(valid):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], valid.astype(int), [0]])))
    return [slice(a, b) for a, b in zip(edges[::2], edges[1::2])]


class Recording:
    def __init__(self, counts, velocity, position, cursor, target, fit_fraction=FIT_FRACTION):
        counts = np.asarray(counts)
        if not np.array_equal(counts, np.rint(counts)):
            raise ValueError("spike counts must be whole numbers")
        self.counts = np.rint(counts).astype(np.int64)
        self.velocity, self.position = np.asarray(velocity, dtype=float), np.asarray(position, dtype=float)
        self.cursor, self.target = np.asarray(cursor), np.asarray(target)
        self.split = int(len(self.counts) * fit_fraction)
        self.n_units = self.counts.shape[1]
        self.grid = GridTask([0], **GRID)
        self.targets = [self.grid.locate(t) for t in self.target]
        self.valid = np.isfinite(self.velocity).all(axis=1) & np.isfinite(self.position).all(axis=1)
        self._chains, self._offline = {}, {}

    @classmethod
    def from_nwb(cls, path=mc_rtt.PATH):
        from neuromirror.session import open_session

        counts, velocity, position, _ = mc_rtt.load(path)
        width = mc_rtt.WIDTH_MS
        with open_session(path) as session:
            cursor = mc_rtt.bin_means(session.signals["cursor_pos"].read(), width)[: len(counts)]
            target = session.signals["target_pos"].read()[width - 1 :: width][: len(counts)]
        return cls(counts, velocity, position, cursor, target)

    def chain(self, name, hardened=False):
        key = (name, hardened)
        if key not in self._chains:
            pieces = runs(self.valid[: self.split])
            counts = [self.counts[r] for r in pieces]
            velocity = [self.velocity[r] for r in pieces]
            if not hardened:
                self._chains[key] = Chain(MODELS[name]().fit(counts, velocity))
            else:
                rows = np.vstack(counts)
                normalizer = RunningNormalizer(rows.mean(axis=0), rows.var(axis=0), HALFLIFE)
                fitted = MODELS[name]().fit([normalizer.run(c) for c in counts], velocity)
                self._chains[key] = Chain(fitted, normalizer, SilenceGuard(rows.mean(axis=0)), gaps=True)
        return self._chains[key]

    def offline_r2(self, chain):
        if chain not in self._offline:
            held, valid = slice(self.split, None), self.valid[self.split:]
            self._offline[chain] = r2(self.velocity[held][valid], chain.predict(self.counts[held])[valid])
        return self._offline[chain]

    def prepare(self):
        for name in REPLAY_DECODERS:
            for hardened in (False, True):
                self.chain(name, hardened)

    def fitted(self):
        parts = [self, self.counts, self.velocity, self.position, self.cursor, self.target, self.targets, self.valid,
                 self.grid]
        for chain in self._chains.values():
            parts += [chain, chain.model, chain.normalizer, chain.guard]
        return [p for p in parts if p is not None]


class RunningR2:
    def __init__(self, window):
        self.window, self.rows = window, deque()
        self.sums = np.zeros((3, 2))

    def add(self, truth, predicted):
        row = np.array([truth, np.square(truth), np.square(truth - predicted)])
        self.rows.append(row)
        self.sums += row
        if len(self.rows) > self.window:
            self.sums -= self.rows.popleft()

    def value(self):
        n = len(self.rows)
        if n < 2:
            return None
        total = self.sums[1] - self.sums[0] ** 2 / n
        if np.any(total <= 0):
            return None
        return float(np.mean(1 - self.sums[2] / total))


class ReplaySession:
    kind = "replay"

    def __init__(self, recording, calibration, decoder="wiener", hardened=False, source="recording"):
        if decoder not in REPLAY_DECODERS or source not in SOURCES:
            raise ValueError(f"replay decodes with {list(REPLAY_DECODERS)} trained on {list(SOURCES)}")
        self.recording, self.calibration = recording, calibration
        self.decoder, self.hardened, self.source = decoder, hardened, source
        self.faults = FaultSet()
        self.fault_rng = np.random.default_rng([calibration.seed, 11])
        self.live = self.chain(decoder, hardened, source).live()
        self.pending = deque()
        self.recent = deque(maxlen=WARM_BINS)
        self.queue, self.commands = [], []
        self.r2 = RunningR2(int(R2_WINDOW_S / DT))
        self.steps = 0
        self.timing = {}

    @property
    def done(self):
        return self.recording.split + self.steps >= len(self.recording.counts)

    def chain(self, decoder, hardened, source):
        owner = self.recording if source == "recording" else self.calibration
        return owner.chain(decoder, hardened)

    def shared(self):
        return self.calibration.fitted() + self.recording.fitted()

    def command(self, command):
        if isinstance(command, dict) and command.get("type") == "source":
            if command.get("name") not in SOURCES:
                raise ValueError(f"source name must be one of {list(SOURCES)}")
            command = dict(command)
        else:
            command = check(command)
            if command["type"] in ("driver", "hand"):
                raise ValueError("a replay has no driver: the recording's hand is fixed")
            if command["type"] == "decoder" and command["name"] not in REPLAY_DECODERS:
                raise ValueError(f"replay decodes with {list(REPLAY_DECODERS)}")
        self.queue.append(command)

    def _apply(self, command):
        kind = command["type"]
        if kind == "fault":
            key, on = command["id"], command["on"]
            if on == (key in self.faults.active):
                return False
            if on:
                rng = np.random.default_rng([self.calibration.seed, 7, self.steps, list(FAULTS).index(key)])
                if key == "top-units":
                    fault = DeadUnits(self.ranking()[:10], name=FAULT_LABELS[key])
                else:
                    fault = FAULTS[key](self.calibration, self.recording.n_units, rng)
                self.faults.add(key, fault, self.steps)
            else:
                self.faults.remove(key)
            return True
        decoder = command["name"] if kind == "decoder" else self.decoder
        hardened = command["on"] if kind == "hardening" else self.hardened
        source = command["name"] if kind == "source" else self.source
        if (decoder, hardened, source) == (self.decoder, self.hardened, self.source):
            return False
        live = self.chain(decoder, hardened, source).live()
        for counts, lost in self.recent:
            if lost:
                live.missing(np.zeros_like(counts))
            else:
                live.step(counts)
        self.live, self.decoder, self.hardened, self.source = live, decoder, hardened, source
        return True

    def ranking(self):
        rec = self.recording
        return ranked_units(rec.chain("wiener").model, rec.counts[: rec.split])

    def step(self):
        if self.done:
            raise ValueError("the replay has reached the end of the recording")
        applied = []
        for command in self.queue:
            if self._apply(command):
                self.commands.append((self.steps, command))
                applied.append(command)
        self.queue = []
        rec, t = self.recording, self.recording.split + self.steps
        t0 = time.perf_counter()
        counts = self.faults.counts(self.steps, rec.counts[t].copy(), self.fault_rng)
        lost = self.faults.lost(self.steps)
        t1 = time.perf_counter()
        decoded = np.asarray(self.live.missing(np.zeros_like(counts)) if lost else self.live.step(counts), dtype=float)
        t2 = time.perf_counter()
        self.pending.append(decoded)
        while len(self.pending) > self.faults.delay_steps + 1:
            self.pending.popleft()
        shown = self.pending.popleft() if len(self.pending) > self.faults.delay_steps else np.zeros(2)
        self.recent.append((counts, lost))
        if rec.valid[t]:
            self.r2.add(rec.velocity[t], shown)
        self.steps += 1
        self.timing = {"faults": 1000 * (t1 - t0), "decoder": 1000 * (t2 - t1)}
        vector = lambda v: [float(v[0]), float(v[1])] if np.isfinite(v).all() else None
        return {"step": self.steps, "time": self.steps * DT, "recording_time": (t + 1) * DT,
                "hand": vector(rec.position[t]), "velocity": vector(rec.velocity[t]), "cursor": vector(rec.cursor[t]),
                "target": rec.targets[t], "decoded": vector(decoded), "applied": vector(shown),
                "counts": [int(c) for c in counts], "lost": bool(lost), "faults": list(self.faults.active),
                "decoder": self.decoder, "hardened": self.hardened, "source": self.source,
                "commands": [dict(c) for c in applied], "r2": self.r2.value(), "done": self.done}
