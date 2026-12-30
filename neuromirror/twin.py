import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from neuromirror import probe
from neuromirror.closed_loop import ClosedLoop
from neuromirror.loop_faults import AddedDelay, DeadUnits, Fault, MissedSpikes
from neuromirror.simulator import MAX_SPEED, START, TARGETS, WORKSPACE, Calibration
from neuromirror.tasks import GridTask, grid_sequence
from neuromirror.user import SimulatedUser

DT = probe.DT
FORMAT = "neuromirror twin training 1"
REPORT = "neuromirror twin report 1"
CURVE_STEPS = 26
SMOOTH_STEPS = 5
LOOK_STEPS = 5
BIN_TRIALS = 5
QUANTILES = (0.05, 0.5, 0.95)
SESSION_S = 120
SESSIONS = 3
DRAWS = 20
CHECK_GAMES = 10
CHECK_PEOPLE = 200
CHECK_QUANTILE = 0.95
DEAD_SHARE = 0.2
DEVICES = {"trackpad": {"rate": 60.0, "pixel": 0.12 / 720, "stale": 0.2},
           "mouse": {"rate": 125.0, "pixel": 0.12 / 720, "stale": 0.0}}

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
    "slow cursor": ("peak hand speed 100 ms", "peak cursor speed per metre", "overshoot", "acquire"),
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


class HandLimit:
    def __init__(self, user, limit=MAX_SPEED):
        self.user, self.limit, self.dt = user, limit, user.dt

    @property
    def last_estimate(self):
        return self.user.last_estimate

    def step(self, cursor, target, bounds=None):
        velocity = self.user.step(cursor, target, bounds)
        speed = np.hypot(*velocity)
        return velocity * (self.limit / speed) if speed > self.limit else velocity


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
    paused = set(session.get("paused trials", []))
    rows = []
    for index, (plan, out) in enumerate(zip(session["trials"], session["outcomes"])):
        f, last = out["first"], out["last"]
        cursor, target = a["cursor"][f:last], a["target"][f:last]
        command, applied = a["command"][f:last], a["applied"][f:last]
        aim = np.array(plan["target"])
        reach = aim - cursor[0]
        distance = float(np.hypot(*reach))
        along = reach / distance if distance > 0 else np.array([1.0, 0.0])
        speed = np.hypot(*command.T)
        width = min(SMOOTH_STEPS, len(command))
        smooth = np.hypot(*np.column_stack([np.convolve(command[:, i], np.ones(width) / width, "valid")
                                            for i in range(2)]).T)
        moving = np.flatnonzero(speed > probe.ONSET_SPEED)
        planned_jump = plan["event"] is not None
        row = {"block": plan["block"], "event": plan["event"] if out["jump step"] is not None else None,
               "missed jump": planned_jump and out["jump step"] is None, "acquired": out["acquired"],
               "paused": index in paused,
               "distance": distance, "onset": moving[0] * DT if len(moving) else np.nan,
               "peak hand speed per metre": float(speed.max() / distance) if distance > 0 else np.nan,
               "peak cursor speed per metre": float(np.hypot(*applied.T).max() / distance) if distance > 0 else np.nan,
               "peak hand speed": float(speed.max()), "peak hand speed 100 ms": float(smooth.max()),
               "time to peak": np.nan, "acquire": np.nan,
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
    every = trial_rows(session)
    rows = [r for r in every if not r["paused"]]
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
        block_rows = [r for r in every if r["block"] == block]
        for start in range(0, len(block_rows), BIN_TRIALS):
            chunk = block_rows[start:start + BIN_TRIALS]
            label = f"trials {start + 1}-{start + len(chunk)}"
            chunk = [r for r in chunk if not r["paused"]]
            for m in measures:
                out[f"{block} {m} {label}"] = quantile([r[m] for r in chunk], 0.5)
            out[f"{block} timeouts {label}"] = float(np.mean([not r["acquired"] for r in chunk])) if chunk else np.nan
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


def training_players(trials, n, seed=0, workers=None, pool=None, device=None, names=NAMES):
    rng = np.random.default_rng([seed, 1])
    people = draw(rng, n, names)
    seeds = [int(s) for s in rng.integers(2**31, size=n)]
    return people, play_many(people, trials, seeds, workers, pool=pool, device=device)


class TwinFit:
    def __init__(self, trials, people=4000, seed=0, workers=None, held=0.2, neighbors=100, pool=None, device=None,
                 names=NAMES):
        players, found = training_players(trials, people, seed, workers, pool, device, names)
        keys = tuple(found[0])
        self.setup(trials, players, np.vstack([vector(s, keys) for s in found]), keys, held, neighbors, device, names)

    @classmethod
    def from_players(cls, trials, people, found, held=0.2, neighbors=100, device=None, names=NAMES):
        fit = cls.__new__(cls)
        keys = tuple(found[0])
        fit.setup(trials, people, np.vstack([vector(s, keys) for s in found]), keys, held, neighbors, device, names)
        return fit

    def setup(self, trials, people, X, keys, held, neighbors, device, names):
        self.trials, self.neighbors, self.device, self.names = trials, neighbors, device, tuple(names)
        self.people, self.X, self.keys, self.held = people, X, tuple(keys), held
        self.surprise_limit = None
        Z = np.array([[to_unit(n, p[n]) for n in self.names] for p in self.people])
        cut = int(round(len(people) * (1 - held)))
        self.models = [HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, early_stopping=True,
                                                     random_state=0).fit(X[:cut], Z[:cut, j])
                       for j in range(len(self.names))]
        self.held_predicted = self.predict_unit(X[cut:])
        self.held_residuals = Z[cut:] - self.held_predicted
        self.spread = self.held_predicted.std(axis=0) + 1e-9

    def save(self, path):
        meta = {"format": FORMAT, "trials": self.trials, "device": self.device, "names": list(self.names),
                "prior": {n: list(PRIOR[n]) for n in self.names}, "keys": list(self.keys), "held": self.held,
                "neighbors": self.neighbors, "surprise limit": self.surprise_limit}
        people = np.array([[p[n] for n in self.names] for p in self.people], dtype=float)
        with open(path, "wb") as f:
            np.savez_compressed(f, people=people, summaries=self.X, meta=np.array(json.dumps(meta)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            meta, people, X = json.loads(str(f["meta"])), f["people"], f["summaries"]
        if meta.get("format") != FORMAT:
            raise ValueError(f"not a twin training file: format {meta.get('format')!r}")
        if meta["prior"] != {n: list(PRIOR[n]) for n in meta["names"]}:
            raise ValueError("the training file was made with different setting ranges than this version uses")
        fit = cls.__new__(cls)
        players = [{n: float(v) for n, v in zip(meta["names"], row)} for row in people]
        fit.setup(meta["trials"], players, X, meta["keys"], meta["held"], meta["neighbors"], meta["device"],
                  meta["names"])
        fit.surprise_limit = meta["surprise limit"]
        return fit

    def surprises(self, found, games=CHECK_GAMES, seed=0, workers=None, pool=None):
        twins = [self.person(s) for s in found]
        seeds = np.random.default_rng([seed, 2]).integers(2**31, size=(len(found), games))
        played = play_many([t for t in twins for _ in range(games)], self.trials, [int(x) for x in seeds.ravel()],
                           workers, pool=pool, device=self.device)
        return [surprise(s, played[i * games:(i + 1) * games], self.keys) for i, s in enumerate(found)]

    def calibrate_check(self, people=CHECK_PEOPLE, games=CHECK_GAMES, seed=0, workers=None, pool=None):
        cut = int(round(len(self.people) * (1 - self.held)))
        held = [dict(zip(self.keys, row)) for row in self.X[cut:cut + people]]
        scores = [r["score"] for r in self.surprises(held, games, seed, workers, pool)]
        self.surprise_limit = float(np.quantile(scores, CHECK_QUANTILE))
        return self.surprise_limit

    def check(self, summary, games=CHECK_GAMES, seed=0, workers=None, pool=None):
        if self.surprise_limit is None:
            raise ValueError("this twin has no model check yet: run calibrate_check first")
        result = self.surprises([summary], games, seed, workers, pool)[0]
        return {**result, "limit": self.surprise_limit, "fits the model": bool(result["score"] <= self.surprise_limit)}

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
                device=None, limit=MAX_SPEED, **extra):
    player = make_player(person, seed, cls, device, **extra)
    return run_session(player, calibration, decoder, seed, seconds, fault, hardened, limit)


def run_session(player, calibration, decoder, seed, seconds, fault=None, hardened=False, limit=MAX_SPEED):
    grid = calibration.grid
    loop = ClosedLoop(player if limit is None else HandLimit(player, limit),
                      calibration.encoder.live(np.random.default_rng([seed, 1])),
                      GridTask(grid_sequence(seed, grid, TARGETS), n=grid, spacing=WORKSPACE / grid, dt=DT), START,
                      decoder=calibration.chain(decoder, hardened).live(), fault=fault or Fault(),
                      fault_rng=np.random.default_rng([seed, 9]), keep_log=False)
    loop.run(int(round(seconds / DT)))
    return loop.task.score()


def surprise(summary, twin_summaries, keys, worst=5):
    X = np.vstack([vector(s, keys) for s in twin_summaries])
    x = vector(summary, keys)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
        ok = np.isfinite(x) & np.isfinite(mean) & (sd > 0)
        z = (x[ok] - mean[ok]) / sd[ok]
    names = np.array(keys)[ok]
    order = np.argsort(-np.abs(z))[:worst]
    return {"score": float(np.mean(np.minimum(z ** 2, 100.0))) if len(z) else np.nan,
            "worst": [(str(names[i]), float(z[i])) for i in order]}


def dead_units(n_units):
    units = np.random.default_rng(38).permutation(n_units)[: round(DEAD_SHARE * n_units)]
    return DeadUnits(units, name=f"{DEAD_SHARE:.0%} of units die")


CONDITIONS = {
    "wiener": ("wiener", 4, lambda n: Fault()),
    "kalman": ("kalman", 4, lambda n: Fault()),
    "wiener, 30% missed spikes": ("wiener", 4, lambda n: MissedSpikes(0.3)),
    "kalman, 30% missed spikes": ("kalman", 4, lambda n: MissedSpikes(0.3)),
    "wiener, 100 ms added delay": ("wiener", 4, lambda n: AddedDelay(0.1)),
    "wiener, 20% of units die": ("wiener", 4, dead_units),
    "wiener, 8x8 grid": ("wiener", 8, lambda n: Fault()),
}
WORKER = {}


def seed_of(*parts):
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1)[0])


def use_calibrations(calibrations):
    WORKER.clear()
    WORKER.update(calibrations)


def start_worker(path=None, seed=0, grids=(4, 8)):
    from neuromirror import mc_rtt

    encoder = mc_rtt.fit_encoder(path or mc_rtt.PATH)
    calibrations = {}
    for grid in grids:
        calibrations[grid] = Calibration(encoder, seed=seed, grid=grid)
        calibrations[grid].prepare()
    use_calibrations(calibrations)


def condition_session(job):
    person, condition, seed, device, seconds, cls, limit = job
    decoder, grid, fault = CONDITIONS[condition]
    cal = WORKER[grid]
    return bci_session(person, cal, decoder, seed, seconds, fault=fault(cal.n_units), cls=cls, device=device,
                       limit=limit)["bits per second"]


def predict(fit, summary, pool=None, conditions=tuple(CONDITIONS), draws=DRAWS, sessions=SESSIONS,
            seconds=SESSION_S, seed=0):
    point, spread = fit.person(summary), fit.draws(summary, draws, seed) if draws else []
    jobs = [(point, c, seed_of(seed, 1, i, k), fit.device, seconds, SimulatedUser, MAX_SPEED)
            for i, c in enumerate(conditions) for k in range(sessions)]
    jobs += [(p, c, seed_of(seed, 2, i, j), fit.device, seconds, SimulatedUser, MAX_SPEED)
             for i, c in enumerate(conditions) for j, p in enumerate(spread)]
    bits = list(pool.map(condition_session, jobs, chunksize=4) if pool is not None else map(condition_session, jobs))
    n = len(conditions) * sessions
    point_bits = np.array(bits[:n]).reshape(len(conditions), sessions)
    spread_bits = np.array(bits[n:]).reshape(len(conditions), len(spread))
    return {c: {"bits per second": float(point_bits[i].mean()),
                "low": float(np.quantile(spread_bits[i], QUANTILES[0])) if len(spread) else None,
                "high": float(np.quantile(spread_bits[i], QUANTILES[-1])) if len(spread) else None,
                "sessions": point_bits[i].tolist(), "draws": spread_bits[i].tolist()}
            for i, c in enumerate(conditions)}


def train(people=8000, device="trackpad", seed=0, workers=None):
    trials = probe.schedule(0)
    chosen = None if device == "none" else DEVICES[device]
    with ProcessPoolExecutor(workers) as pool:
        players, found = training_players(trials, people, seed, pool=pool, device=chosen)
        fit = TwinFit.from_players(trials, players, found, device=chosen)
        fit.calibrate_check(seed=seed, pool=pool)
    return fit


def push_limit(fit, summary):
    if "effort" not in fit.names or "max_speed" not in fit.names:
        return None
    i, k = fit.names.index("effort"), fit.names.index("max_speed")
    _, unit = fit.samples(summary)
    values = [from_unit("effort", u[i]) * from_unit("max_speed", u[k]) for u in unit]
    return {"estimate": float(np.median(values)), "low": float(np.quantile(values, QUANTILES[0])),
            "high": float(np.quantile(values, QUANTILES[-1]))}


def report(fit, session, pool=None, conditions=tuple(CONDITIONS), draws=DRAWS, seed=0):
    if session["trials"] != fit.trials:
        raise ValueError("this session was played on a different probe game than the twin was trained on")
    summary = summaries(session)
    predictions = predict(fit, summary, pool, conditions, draws, seed=seed)
    return {"format": REPORT, "training device": fit.device, "session device": session.get("device", {}),
            "settings": fit.estimate(summary), "push limit": push_limit(fit, summary),
            "model check": fit.check(summary, seed=seed, pool=pool),
            "predictions": {c: {k: r[k] for k in ("bits per second", "low", "high")} for c, r in predictions.items()}}
