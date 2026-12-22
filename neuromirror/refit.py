import numpy as np

from neuromirror.tasks import target_changes


def intended_velocity(cursor, decoded, target, half_width):
    cursor, decoded, target = (np.asarray(x, dtype=float) for x in (cursor, decoded, target))
    toward = target - cursor
    distance = np.hypot(toward[:, 0], toward[:, 1])
    speed = np.hypot(decoded[:, 0], decoded[:, 1])
    out = np.zeros_like(decoded)
    moving = distance > 0
    out[moving] = toward[moving] * (speed[moving] / distance[moving])[:, None]
    on_target = np.all(np.abs(toward) < half_width, axis=1)
    out[on_target] = 0.0
    return out


def kept_runs(target, skip):
    keep = np.ones(len(target), dtype=bool)
    for change in target_changes(target):
        keep[change : change + skip] = False
    edges = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(int), [0]])))
    return [slice(a, b) for a, b in zip(edges[::2], edges[1::2])]


def refit(make, log, half_width, correct=True, skip=0):
    velocity = intended_velocity(log["cursor"], log["decoded"], log["target"], half_width) if correct else log["decoded"]
    runs = kept_runs(log["target"], skip)
    return make().fit([log["counts"][r] for r in runs], [velocity[r] for r in runs])
