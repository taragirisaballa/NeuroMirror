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


class TargetTask:
    def __init__(self, sequence, half_width=0.0075, hold=0.45, dt=0.02):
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
