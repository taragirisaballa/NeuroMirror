import numpy as np

ONSET_SPEED = 0.05


def grid_targets(n=8, spacing=0.015, center=(0.0, 0.06)):
    offsets = (np.arange(n) - (n - 1) / 2) * spacing
    return np.array([(center[0] + x, center[1] + y) for y in offsets for x in offsets])


def random_sequence(targets, count, rng):
    order = [int(rng.integers(len(targets)))]
    while len(order) < count:
        nxt = int(rng.integers(len(targets) - 1))
        order.append(nxt + (nxt >= order[-1]))
    return targets[order]


def grid_sequence(seed, n, count=3000):
    rng = np.random.default_rng(seed)
    return [int(i) for i in random_sequence(np.arange(n * n)[:, None], count, rng)[:, 0]]


class TargetTask:
    def __init__(self, sequence, half_width=0.0075, hold=0.44, dt=0.02):
        self.sequence, self.half_width, self.dt = np.asarray(sequence, dtype=float), half_width, dt
        self.hold_steps = int(round(hold / dt))
        self.index, self.held, self.acquired = 0, 0, []
        self.steps = 0

    @property
    def done(self):
        return self.index >= len(self.sequence)

    @property
    def target(self):
        return self.sequence[min(self.index, len(self.sequence) - 1)]

    def inside(self, cursor):
        return bool(np.all(np.abs(np.asarray(cursor) - self.target) < self.half_width))

    def step(self, cursor):
        self.steps += 1
        if self.done:
            return
        self.held = self.held + 1 if self.inside(cursor) else 0
        if self.held >= self.hold_steps:
            self.acquired.append(self.steps)
            self.index, self.held = self.index + 1, 0


class GridTask:
    def __init__(self, sequence, n=8, spacing=0.015, center=(0.0, 0.06), hold=0.44, timeout=10.0, dt=0.02):
        self.targets = grid_targets(n, spacing, center)
        self.sequence = list(sequence)
        self.n, self.spacing, self.dt = n, spacing, dt
        self.origin = np.asarray(center) - (n - 1) / 2 * spacing
        self.bounds = (np.asarray(center) - n / 2 * spacing, np.asarray(center) + n / 2 * spacing)
        self.hold_steps, self.timeout_steps = int(round(hold / dt)), int(round(timeout / dt))
        self.index = self.steps = self.trial_steps = self.held = 0
        self.cell = self.locked = None
        self.trials = []

    @property
    def done(self):
        return self.index >= len(self.sequence)

    @property
    def choices(self):
        return len(self.targets)

    @property
    def progress(self):
        return self.held / self.hold_steps

    @property
    def target_index(self):
        return self.sequence[min(self.index, len(self.sequence) - 1)]

    @property
    def target(self):
        return self.targets[self.target_index]

    def locate(self, cursor):
        if not np.isfinite(cursor).all():
            return None
        col, row = np.floor((np.asarray(cursor) - self.origin) / self.spacing + 0.5).astype(int)
        return int(row * self.n + col) if 0 <= col < self.n and 0 <= row < self.n else None

    def finish(self, selected):
        self.trials.append({"target": self.target_index, "selected": selected, "steps": self.trial_steps,
                            "end": self.steps})
        self.index += 1
        self.trial_steps = self.held = 0
        self.cell = None
        if selected is not None:
            self.locked = selected

    def step(self, cursor):
        self.steps += 1
        if self.done:
            return None
        self.trial_steps += 1
        cell = self.locate(cursor)
        if cell != self.locked:
            self.locked = None
        if cell is not None and cell == self.locked:
            cell = None
        self.held = self.held + 1 if cell is not None and cell == self.cell else int(cell is not None)
        self.cell = cell
        if self.held >= self.hold_steps:
            self.finish(cell)
            return cell
        if self.trial_steps >= self.timeout_steps:
            self.finish(None)
        return None

    def score(self):
        correct = sum(t["selected"] == t["target"] for t in self.trials)
        wrong = sum(t["selected"] is not None and t["selected"] != t["target"] for t in self.trials)
        seconds = self.steps * self.dt
        return {"trials": len(self.trials), "correct": correct, "wrong": wrong,
                "timed out": sum(t["selected"] is None for t in self.trials), "seconds": seconds,
                "bits per second": bitrate(len(self.targets), correct, wrong, seconds)}


def bitrate(n_targets, correct, wrong, seconds):
    return float(np.log2(n_targets - 1) * max(correct - wrong, 0) / seconds) if seconds > 0 else 0.0


def hand_control(user, task, start, max_steps):
    cursor = np.asarray(start, dtype=float)
    log = {"cursor": [], "velocity": [], "target": []}
    for _ in range(max_steps):
        if task.done:
            break
        log["target"].append(task.target.copy())
        log["cursor"].append(cursor.copy())
        velocity = user.step(cursor, task.target)
        log["velocity"].append(velocity)
        cursor = cursor + user.dt * velocity
        task.step(cursor)
    return {k: np.array(v) for k, v in log.items()}


def target_changes(target):
    moved = np.any(np.abs(np.diff(target, axis=0)) > 1e-9, axis=1) & np.all(np.isfinite(target[1:]), axis=1)
    return np.flatnonzero(moved) + 1


def reach_metrics(cursor, velocity, target, dt, half_width=0.0075, early=0.1):
    starts = target_changes(target)
    look = int(round(early / dt))
    rows = []
    for a, b in zip(starts[:-1], starts[1:]):
        c, v = cursor[a:b], velocity[a:b]
        if not (np.isfinite(c).all() and np.isfinite(v).all()):
            continue
        speed = np.hypot(v[:, 0], v[:, 1])
        moving = np.flatnonzero(speed > ONSET_SPEED)
        inside = np.all(np.abs(c - target[a]) < half_width, axis=1)
        outside = np.flatnonzero(~inside)
        steps = np.hypot(*np.diff(c, axis=0).T)
        row = {"distance": float(np.hypot(*(target[a] - c[0]))), "interval": (b - a) * dt,
               "peak speed": float(speed.max()), "onset": moving[0] * dt if len(moving) else np.nan,
               "acquire": np.nan, "path efficiency": np.nan, "hold path": np.nan, "initial error": np.nan}
        if inside[-1] and len(outside):
            entry = outside[-1] + 1
            row["acquire"] = entry * dt
            row["path efficiency"] = float(np.hypot(*(c[entry] - c[0])) / steps[:entry].sum())
            row["hold path"] = float(steps[entry:].sum())
        if len(moving) and moving[0] + look < len(c):
            k = moving[0]
            went, wanted = c[k + look] - c[k], target[a] - c[k]
            row["initial error"] = float(abs(np.degrees(np.arctan2(went[0] * wanted[1] - went[1] * wanted[0],
                                                                   went @ wanted))))
        rows.append(row)
    return {k: np.array([r[k] for r in rows]) for k in rows[0]} if rows else {}
