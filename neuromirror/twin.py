from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from neuromirror import probe
from neuromirror.closed_loop import ClosedLoop
from neuromirror.loop_faults import Fault
from neuromirror.simulator import START, TARGETS, WORKSPACE
from neuromirror.tasks import GridTask, grid_sequence
from neuromirror.user import SimulatedUser

DT = probe.DT
CURVE_STEPS = 26
LOOK_STEPS = 5
BIN_TRIALS = 5
QUANTILES = (0.05, 0.5, 0.95)

PRIOR = {
    "reaction": (0.18, 0.45, "linear"),
    "reaction_sd": (0.02, 0.10, "linear"),
    "correction": (0.08, 0.30, "linear"),
    "delay": (0.06, 0.26, "steps"),
    "omega": (4.0, 14.0, "linear"),
    "zeta": (0.6, 1.6, "linear"),
    "aim": (0.0, 0.4, "linear"),
    "aim_tau": (0.05, 0.5, "log"),
    "noise": (0.0, 0.5, "linear"),
    "tremor": (0.02, 1.0, "log"),
    "max_speed": (0.2, 0.8, "linear"),
    "adapt": (2.0, 100.0, "log"),
    "effort": (1.0, 3.0, "linear"),
    "share": (0.3, 1.0, "linear"),
    "lapse": (0.0, 0.2, "linear"),
}
NAMES = tuple(PRIOR)

LEARNING = {
    "gain": ("peak cursor speed per metre", "peak hand speed per metre", "acquire"),
    "gain washout": ("peak cursor speed per metre", "peak hand speed per metre", "acquire"),
    "rotation": ("signed initial error", "acquire"),
    "rotation washout": ("signed initial error", "acquire"),
    "lag": ("overshoot", "path efficiency", "acquire"),
    "lag washout": ("overshoot", "path efficiency", "acquire"),
}


def levels(name):
    low, high, _ = PRIOR[name]
    return int(round((high - low) / DT)) + 1


def to_unit(name, value):
    low, high, kind = PRIOR[name]
    if kind == "log":
        return (np.log(value) - np.log(low)) / (np.log(high) - np.log(low))
    if kind == "steps":
        return (round((value - low) / DT) + 0.5) / levels(name)
    return (value - low) / (high - low)


def from_unit(name, u):
    low, high, kind = PRIOR[name]
    u = float(np.clip(u, 0.0, 1.0))
    if kind == "log":
        return float(np.exp(np.log(low) + u * (np.log(high) - np.log(low))))
    if kind == "steps":
        return float(low + DT * min(int(u * levels(name)), levels(name) - 1))
    return float(low + u * (high - low))


def draw(rng, n, names=NAMES):
    return [{name: from_unit(name, u) for name, u in zip(names, row)} for row in rng.uniform(size=(n, len(names)))]


def settings(person):
    p = dict(person)
    omega, zeta = p.pop("omega"), p.pop("zeta")
    return {**p, "stiffness": omega ** 2, "damping": 2 * zeta * omega, "effort": p["effort"] * p["max_speed"]}


def make_user(person, rng, cls=SimulatedUser, **extra):
    return cls(dt=DT, rng=rng, **settings(person), **extra)


class Device:
    def __init__(self, user, rate, pixel, stale, rng):
        self.user, self.dt, self.rate, self.pixel, self.stale, self.rng = user, user.dt, rate, pixel, stale, rng
        self.time, self.hand, self.reported, self.shown = 0.0, np.zeros(2), np.zeros(2), None

    @property
    def last_estimate(self):
        return self.user.last_estimate

    def step(self, cursor, target, bounds=None):
        if self.shown is None or self.rng.random() >= self.stale:
            self.shown = np.array(cursor, dtype=float)
        velocity = self.user.step(self.shown, target, bounds)
        t0, t1 = self.time, self.time + self.dt
        events = np.arange(np.ceil(t0 * self.rate - 1e-9), np.floor(t1 * self.rate + 1e-9) + 1) / self.rate
        events = events[(events > t0 + 1e-12) & (events <= t1 + 1e-12)]
        if len(events):
            seen = np.round((self.hand + velocity * (events[-1] - t0)) / self.pixel) * self.pixel
            command = (seen - self.reported) / self.dt
            self.reported = seen
        else:
            command = np.zeros(2)
        self.hand = self.hand + velocity * self.dt
        self.time = t1
        return command


def make_player(person, seed, cls=SimulatedUser, device=None, **extra):
    user = make_user(person, np.random.default_rng(seed), cls=cls, **extra)
    if device is None:
        return user
    return Device(user, device["rate"], device["pixel"], device["stale"], np.random.default_rng([seed, 5]))


def signed_angle(went, wanted):
    return float(np.degrees(np.arctan2(went[0] * wanted[1] - went[1] * wanted[0], went @ wanted)))


def sideways(direction):
    return np.array([-direction[1], direction[0]])


def trial_rows(session):
    a = probe.arrays(session)
    hold = int(round(probe.HOLD_S / session["dt"]))
    rows = []
    for plan, out in zip(session["trials"], session["outcomes"]):
        f, last = out["first"], out["last"]
        cursor, target = a["cursor"][f:last], a["target"][f:last]
        command, applied = a["command"][f:last], a["applied"][f:last]
        aim = np.array(plan["target"])
        reach = aim - cursor[0]
        distance = float(np.hypot(*reach))
        along = reach / distance if distance > 0 else np.array([1.0, 0.0])
        speed = np.hypot(*command.T)
        moving = np.flatnonzero(speed > probe.ONSET_SPEED)
        planned_jump = plan["event"] is not None
        row = {"block": plan["block"], "event": plan["event"] if out["jump step"] is not None else None,
               "missed jump": planned_jump and out["jump step"] is None, "acquired": out["acquired"],
               "distance": distance, "onset": moving[0] * DT if len(moving) else np.nan,
               "peak hand speed per metre": float(speed.max() / distance) if distance > 0 else np.nan,
               "peak cursor speed per metre": float(np.hypot(*applied.T).max() / distance) if distance > 0 else np.nan,
               "peak hand speed": float(speed.max()), "time to peak": np.nan, "acquire": np.nan,
               "path efficiency": np.nan, "signed initial error": np.nan, "hold jitter": np.nan, "hold path": np.nan,
               "overshoot": float(((cursor - cursor[0]) @ along).max() / distance - 1) if distance > 0 else np.nan,
               "response": None}
        if len(moving):
            k = moving[0]
            row["time to peak"] = int(np.argmax(speed[k:])) * DT
            if k + LOOK_STEPS < len(cursor):
                went, wanted = cursor[k + LOOK_STEPS] - cursor[k], target[k] - cursor[k]
                if np.hypot(*went) > 0:
                    row["signed initial error"] = signed_angle(wanted, went)
        if out["acquired"] and len(cursor) > hold:
            inside = np.all(np.abs(cursor - target) < probe.HALF_WIDTH, axis=1)
            outside = np.flatnonzero(~inside)
            entry = outside[-1] + 1 if len(outside) else 0
            path = np.hypot(*np.diff(cursor, axis=0).T)
            row["acquire"] = entry * DT
            if entry > 0 and path[:entry].sum() > 0:
                row["path efficiency"] = float(np.hypot(*(cursor[entry] - cursor[0])) / path[:entry].sum())
            held = command[-hold:]
            row["hold jitter"] = float(np.sqrt(np.mean(np.sum((held - held.mean(axis=0)) ** 2, axis=1))))
            row["hold path"] = float(path[-(hold - 1):].sum())
        if row["event"] is not None:
            j = out["jump step"] - f
            toward = plan["side"] * sideways(along) * (1.0 if row["event"] == "target jump" else -1.0)
            response = np.full(CURVE_STEPS, np.nan)
            seen = command[j:j + CURVE_STEPS] @ toward
            response[:len(seen)] = seen
            row["response"] = response
        rows.append(row)
    return rows


def quantile(values, q):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.quantile(values, q)) if len(values) else np.nan


def summaries(session):
    rows = trial_rows(session)
    out = {}
    base = [r for r in rows if r["block"] == "baseline" and r["event"] is None and not r["missed jump"]]
    col = {k: [r[k] for r in base] for k in base[0]} if base else {}

    def put(name, values, q):
        out[name] = quantile(values, q) if base else np.nan

    for q in (0.1, 0.25, 0.5, 0.75, 0.9):
        put(f"onset q{q:g}", col.get("onset", []), q)
    for name in ("peak hand speed", "time to peak", "path efficiency", "overshoot", "hold jitter", "hold path"):
        put(f"{name} median", col.get(name, []), 0.5)
    for q in (0.1, 0.5, 0.9):
        put(f"acquire q{q:g}", col.get("acquire", []), q)
    put("path efficiency q0.1", col.get("path efficiency", []), 0.1)
    errors = np.abs(np.asarray(col.get("signed initial error", []), dtype=float))
    put("initial error median", errors, 0.5)
    put("initial error q0.9", errors, 0.9)
    if base:
        d, p = np.array(col["distance"]), np.array(col["peak hand speed"])
        out["peak speed slope"] = float(np.sum(d * p) / np.sum(d * d))
        out["timeouts"] = float(np.mean([not r["acquired"] for r in base]))
    else:
        out["peak speed slope"] = out["timeouts"] = np.nan
    for kind in ("target jump", "cursor jump"):
        curves = [r["response"] for r in rows if r["event"] == kind]
        mean = np.nanmean(np.vstack(curves), axis=0) if curves else np.full(CURVE_STEPS, np.nan)
        for k, value in enumerate(mean):
            out[f"{kind} {k * 20} ms"] = float(value)
    for block, measures in LEARNING.items():
        block_rows = [r for r in rows if r["block"] == block]
        for start in range(0, len(block_rows), BIN_TRIALS):
            chunk = block_rows[start:start + BIN_TRIALS]
            for m in measures:
                out[f"{block} {m} trials {start + 1}-{start + len(chunk)}"] = quantile([r[m] for r in chunk], 0.5)
            out[f"{block} timeouts trials {start + 1}-{start + len(chunk)}"] = float(
                np.mean([not r["acquired"] for r in chunk]))
    return out


def vector(summary, keys):
    return np.array([summary.get(k, np.nan) for k in keys], dtype=float)


def play_person(job):
    person, trials, seed, cls, extra, device = job
    return summaries(probe.play(make_player(person, seed, cls, device, **extra), trials))


def play_many(people, trials, seeds, workers=None, cls=SimulatedUser, extra=None, pool=None, device=None):
    jobs = [(p, trials, s, cls, extra or {}, device) for p, s in zip(people, seeds)]
    if pool is not None:
        return list(pool.map(play_person, jobs, chunksize=8))
    if workers == 1:
        return [play_person(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as own:
        return list(own.map(play_person, jobs, chunksize=8))


class TwinFit:
    def __init__(self, trials, people=4000, seed=0, workers=None, held=0.2, neighbors=100, pool=None, device=None,
                 names=NAMES):
        self.trials, self.neighbors, self.device, self.names = trials, neighbors, device, tuple(names)
        rng = np.random.default_rng([seed, 1])
        self.people = draw(rng, people, self.names)
        seeds = [int(s) for s in rng.integers(2**31, size=people)]
        found = play_many(self.people, trials, seeds, workers, pool=pool, device=device)
        self.keys = tuple(found[0])
        X = np.vstack([vector(s, self.keys) for s in found])
        Z = np.array([[to_unit(n, p[n]) for n in self.names] for p in self.people])
        cut = int(round(people * (1 - held)))
        self.models = [HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, early_stopping=True,
                                                     random_state=0).fit(X[:cut], Z[:cut, j])
                       for j in range(len(self.names))]
        self.held_predicted = self.predict_unit(X[cut:])
        self.held_residuals = Z[cut:] - self.held_predicted
        self.spread = self.held_predicted.std(axis=0) + 1e-9

    def predict_unit(self, X):
        X = np.atleast_2d(X)
        return np.column_stack([m.predict(X) for m in self.models])

    def samples(self, summary, k=None):
        center = self.predict_unit(vector(summary, self.keys))[0]
        distance = np.sum(((self.held_predicted - center) / self.spread) ** 2, axis=1)
        nearest = np.argsort(distance)[: k or self.neighbors]
        unit = np.clip(center + self.held_residuals[nearest], 0.0, 1.0)
        return center, unit

    def estimate(self, summary):
        center, unit = self.samples(summary)
        out = {}
        for j, name in enumerate(self.names):
            low, high = np.quantile(unit[:, j], [QUANTILES[0], QUANTILES[-1]])
            out[name] = {"estimate": from_unit(name, center[j]), "low": from_unit(name, low),
                         "high": from_unit(name, high)}
        return out

    def person(self, summary):
        return {name: v["estimate"] for name, v in self.estimate(summary).items()}

    def draws(self, summary, n, seed=0):
        _, unit = self.samples(summary)
        picked = np.random.default_rng(seed).choice(len(unit), size=min(n, len(unit)), replace=False)
        return [{name: from_unit(name, u) for name, u in zip(self.names, row)} for row in unit[picked]]


def bci_session(person, calibration, decoder, seed, seconds, fault=None, hardened=False, cls=SimulatedUser,
                device=None, **extra):
    grid = calibration.grid
    loop = ClosedLoop(make_player(person, seed, cls, device, **extra),
                      calibration.encoder.live(np.random.default_rng([seed, 1])),
                      GridTask(grid_sequence(seed, grid, TARGETS), n=grid, spacing=WORKSPACE / grid, dt=DT), START,
                      decoder=calibration.chain(decoder, hardened).live(), fault=fault or Fault(),
                      fault_rng=np.random.default_rng([seed, 9]), keep_log=False)
    loop.run(int(round(seconds / DT)))
    return loop.task.score()


def surprise(summary, twin_summaries, keys, worst=5):
    X = np.vstack([vector(s, keys) for s in twin_summaries])
    x = vector(summary, keys)
    with np.errstate(all="ignore"):
        mean, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
        ok = np.isfinite(x) & np.isfinite(mean) & (sd > 0)
        z = (x[ok] - mean[ok]) / sd[ok]
    names = np.array(keys)[ok]
    order = np.argsort(-np.abs(z))[:worst]
    return {"score": float(np.mean(np.minimum(z ** 2, 100.0))) if len(z) else np.nan,
            "worst": [(str(names[i]), float(z[i])) for i in order]}
