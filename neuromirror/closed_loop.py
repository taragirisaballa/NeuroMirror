from collections import deque

import numpy as np

from neuromirror.encoding import kinematic_features
from neuromirror.loop_faults import Fault

NAMES = ("vx", "vy", "speed", "px", "py")


class ClosedLoop:
    def __init__(self, user, encoder, task, start, decoder=None, fault=None, fault_rng=None, keep_log=True):
        self.user, self.encoder, self.task, self.decoder = user, encoder, task, decoder
        self.fault = fault if fault is not None else Fault()
        self.fault_rng = fault_rng if fault_rng is not None else np.random.default_rng(0)
        self.cursor = np.asarray(start, dtype=float)
        self.pending = deque()
        self.steps = 0
        self.keep_log = keep_log
        self.log = {"cursor": [], "intended": [], "decoded": [], "target": [], "counts": [], "lost": []}

    def decode(self, intended, counts, lost):
        if self.decoder is None:
            return intended
        if lost:
            blank = np.zeros_like(counts)
            return self.decoder.missing(blank) if hasattr(self.decoder, "missing") else self.decoder.step(blank)
        return self.decoder.step(counts)

    def step(self):
        task, user = self.task, self.user
        target = task.target.copy()
        intended = user.step(self.cursor, target)
        features = kinematic_features(intended[None, :], user.last_estimate[None, :], NAMES)[0]
        counts = self.fault.counts(self.steps, self.encoder.step(features), self.fault_rng)
        lost = self.fault.lost(self.steps)
        decoded = np.asarray(self.decode(intended, counts, lost), dtype=float)
        self.pending.append(decoded)
        while len(self.pending) > self.fault.delay_steps + 1:
            self.pending.popleft()
        applied = self.pending.popleft() if len(self.pending) > self.fault.delay_steps else np.zeros(2)
        record = {"cursor": self.cursor.copy(), "intended": intended, "decoded": decoded, "target": target,
                  "counts": counts, "lost": lost}
        if self.keep_log:
            for key, value in record.items():
                self.log[key].append(value)
        self.cursor = self.cursor + user.dt * applied
        bounds = getattr(task, "bounds", None)
        if bounds is not None:
            self.cursor = np.clip(self.cursor, *bounds)
        self.steps += 1
        record["selected"] = task.step(self.cursor)
        record["applied"] = applied
        return record

    def run(self, max_steps):
        for _ in range(max_steps):
            if self.task.done:
                break
            self.step()
        return {k: np.array(v) for k, v in self.log.items()}
