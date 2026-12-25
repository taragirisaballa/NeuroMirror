import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from neuromirror import mc_rtt, probe, twin
from neuromirror.closed_loop import ClosedLoop
from neuromirror.loop_faults import Fault, MissedSpikes
from neuromirror.simulator import ADAPT_S, START, TARGETS, WORKSPACE, Calibration, user_params
from neuromirror.tasks import GridTask, grid_sequence
from neuromirror.user import SimulatedUser

OUT = Path("results/twin_recovery.json")
WORKERS = 10
TRAIN = 4000
TEST = 200
BCI_PEOPLE = 100
ODD_PEOPLE = 30
SCALES = (0.5, 1.0, 2.0)
SESSION_S = 120
SESSIONS = 3
DRAWS = 20
CHECK_GAMES = 10
CONDITIONS = (("wiener", None), ("kalman", None), ("wiener", "30% missed spikes"))

CRITERIA = {
    "every setting's 90% range holds the truth for this share of test people": (0.85, 0.95),
    "twin's bits/s error, at most this many times the noise floor": 1.5,
    "twin's bits/s error, at most this share of the generic user's": 0.5,
    "model check flags at most this share of people who fit the model": 0.10,
}

cal = None


def start():
    global cal
    cal = Calibration(mc_rtt.fit_encoder(), seed=0, grid=4)
    cal.prepare()


def seed_of(*parts):
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1)[0])


class TwoRateUser(SimulatedUser):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.states = [self.state(self.adapt / 5), self.state(self.adapt * 3)]

    def state(self, window):
        return {"zz": self.zz.copy(), "vz": self.vz.copy(), "start": np.full(2, float(window)),
                "keep": np.exp(-self.dt / window), "model": self.model.copy(), "lag": self.lag}

    def learn(self, bounds):
        appends = len(self.cursors) > self.delay_steps
        for i, state in enumerate(self.states):
            if i and appends:
                self.seen.pop()
                self.walls.pop()
            self.zz, self.vz, self.start, self.keep = state["zz"], state["vz"], state["start"], state["keep"]
            self.model, self.lag = state["model"], state["lag"]
            super().learn(bounds)
            state["model"], state["lag"] = self.model.copy(), self.lag
        self.model = (self.states[0]["model"] + self.states[1]["model"]) / 2
        self.lag = int(round((self.states[0]["lag"] + self.states[1]["lag"]) / 2))


class PartialUser(SimulatedUser):
    SHARE = 0.5

    @property
    def gain(self):
        return np.eye(2) + self.SHARE * (self.model[:, :2] - np.eye(2))

    @property
    def bias(self):
        return self.SHARE * self.model[:, 2]


class LapseUser(SimulatedUser):
    CHANCE, LONGEST_S = 0.1, 1.5

    def reaction_steps(self, mean=None):
        steps = super().reaction_steps(mean)
        if self.rng.random() < self.CHANCE:
            steps += int(round(self.rng.uniform(0.5, self.LONGEST_S) / self.dt))
        return steps


class TiringUser(SimulatedUser):
    FULL_S = 300.0

    def reset(self):
        super().reset()
        self.elapsed = 0
        self.fresh = (self.tremor, self.max_speed)

    def step(self, cursor, target, bounds=None):
        tired = min(self.elapsed * self.dt / self.FULL_S, 1.0)
        self.tremor = self.fresh[0] * (1 + tired)
        self.max_speed = self.fresh[1] * (1 - 0.2 * tired)
        self.elapsed += 1
        return super().step(cursor, target, bounds)


class BurstyUser(SimulatedUser):
    EVERY = 5

    def reset(self):
        super().reset()
        self.count, self.held = 0, np.zeros(2)

    def step(self, cursor, target, bounds=None):
        sent = super().step(cursor, target, bounds)
        if self.count % self.EVERY == 0:
            self.held = sent.copy()
        self.count += 1
        if self.adapt:
            self.commands.pop()
            self.history.pop()
            self.commands.append(self.gain @ self.held + self.bias)
            self.history.append(self.held.copy())
        return self.held.copy()


class Device:
    def __init__(self, user, rate, pixel, stale, rng):
        self.user, self.dt, self.rate, self.pixel, self.stale, self.rng = user, user.dt, rate, pixel, stale, rng
        self.time, self.hand, self.reported, self.shown = 0.0, np.zeros(2), np.zeros(2), None
        self.last_event = 0.0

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
            at = self.hand + velocity * (events[-1] - t0)
            seen = np.round(at / self.pixel) * self.pixel
            command = (seen - self.reported) / self.dt
            self.reported = seen
        else:
            command = np.zeros(2)
        self.hand = self.hand + velocity * self.dt
        self.time = t1
        return command


ODD = {
    "two learning speeds": TwoRateUser,
    "learning that stops halfway": PartialUser,
    "attention lapses": LapseUser,
    "getting tired": TiringUser,
    "moving in bursts": BurstyUser,
}
DEVICES = {
    "mouse, 125 Hz, 1 px = 0.17 mm": (125.0, 0.12 / 720, 0.0),
    "trackpad, 60 Hz, 1 px = 0.17 mm, 20% stale frames": (60.0, 0.12 / 720, 0.2),
    "coarse, 60 Hz, 1 px = 0.5 mm, 20% stale frames": (60.0, 0.0005, 0.2),
}


def build(person, seed, kind=None):
    rng = np.random.default_rng(seed)
    if kind in ODD:
        return twin.make_user(person, rng, cls=ODD[kind])
    user = twin.make_user(person, rng)
    if kind in DEVICES:
        rate, pixel, stale = DEVICES[kind]
        return Device(user, rate, pixel, stale, np.random.default_rng([seed, 5]))
    return user


def probe_job(job):
    person, trials, seed, kind = job
    return twin.summaries(probe.play(build(person, seed, kind), trials))


def bci_job(job):
    person, decoder, fault, seed, kind, generic = job
    broken = {"30% missed spikes": MissedSpikes(0.3)}[fault] if fault else Fault()
    if generic:
        user = SimulatedUser(dt=twin.DT, rng=np.random.default_rng(seed), **generic)
    else:
        user = build(person, seed, kind)
    loop = ClosedLoop(user, cal.encoder.live(np.random.default_rng([seed, 1])),
                      GridTask(grid_sequence(seed, cal.grid, TARGETS), n=cal.grid, spacing=WORKSPACE / cal.grid,
                               dt=twin.DT), START, decoder=cal.chain(decoder).live(), fault=broken,
                      fault_rng=np.random.default_rng([seed, 9]), keep_log=False)
    loop.run(int(round(SESSION_S / twin.DT)))
    return loop.task.score()["bits per second"]


def bci_runs(pool, jobs):
    return list(pool.map(bci_job, jobs, chunksize=4))


def setting_scores(fit, people, found):
    est = [fit.estimate(s) for s in found]
    out = {}
    for n in twin.NAMES:
        truth = np.array([twin.to_unit(n, p[n]) for p in people])
        got = np.array([twin.to_unit(n, e[n]["estimate"]) for e in est])
        inside = [e[n]["low"] - 1e-12 <= p[n] <= e[n]["high"] + 1e-12 for p, e in zip(people, est)]
        out[n] = {"R2": float(1 - np.sum((got - truth) ** 2) / np.sum((truth - truth.mean()) ** 2)),
                  "range holds the truth": float(np.mean(inside)),
                  "range width (share of prior)": float(np.mean([
                      twin.to_unit(n, e[n]["high"]) - twin.to_unit(n, e[n]["low"]) for e in est]))}
    return est, out


def person_sessions(pool, people, tag, kind=None, generic=None):
    jobs = [(p, d, f, seed_of(i, tag, c, k), kind, generic)
            for i, p in enumerate(people) for c, (d, f) in enumerate(CONDITIONS) for k in range(SESSIONS)]
    bits = np.array(bci_runs(pool, jobs)).reshape(len(people), len(CONDITIONS), SESSIONS)
    return bits


def prediction_scores(truth, repeat, twin_bits, generic_bits=None):
    out = {}
    for c, (d, f) in enumerate(CONDITIONS):
        name = f"{d}{', ' + f if f else ''}"
        t = truth[:, c].mean(axis=1)
        row = {"truth mean bits/s": float(t.mean()),
               "twin error (median |twin - truth|)": float(np.median(np.abs(twin_bits[:, c].mean(axis=1) - t))),
               "rank correlation twin vs truth": float(rank_corr(twin_bits[:, c].mean(axis=1), t))}
        if repeat is not None:
            row["noise floor (median |repeat - truth|)"] = float(np.median(np.abs(repeat[:, c].mean(axis=1) - t)))
        if generic_bits is not None:
            for g, bits in generic_bits.items():
                row[f"{g} error"] = float(np.median(np.abs(bits[:, c].mean(axis=1) - t)))
        out[name] = row
    return out


def rank_corr(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1] if np.std(ra) > 0 and np.std(rb) > 0 else np.nan


def model_check(pool, fit, people_found, trials, tag):
    jobs, owners = [], []
    for i, s in enumerate(people_found):
        est = fit.person(s)
        for g in range(CHECK_GAMES):
            jobs.append((est, trials, seed_of(i, tag, g), None))
            owners.append(i)
    games = list(pool.map(probe_job, jobs, chunksize=8))
    out = []
    for i, s in enumerate(people_found):
        mine = [games[j] for j, o in enumerate(owners) if o == i]
        out.append(twin.surprise(s, mine, fit.keys))
    return out


def main():
    t0 = time.perf_counter()
    results = {"criteria": CRITERIA, "prior": {k: list(v) for k, v in twin.PRIOR.items()}, "train people": TRAIN,
               "test people": TEST, "BCI people": BCI_PEOPLE, "session s": SESSION_S, "sessions": SESSIONS,
               "conditions": [list(c) for c in CONDITIONS], "draws": DRAWS, "check games": CHECK_GAMES}
    rng = np.random.default_rng(2026)
    test = twin.draw(rng, TEST)
    odd = {k: twin.draw(np.random.default_rng([2026, i]), ODD_PEOPLE) for i, k in enumerate(list(ODD) + list(DEVICES))}
    generic = {"generic user (step 22)": user_params(),
               "generic adapting user (step 34)": {**user_params(), "adapt": ADAPT_S}}

    with ProcessPoolExecutor(WORKERS, initializer=start) as pool:
        fits, found_by_scale = {}, {}
        for scale in SCALES:
            trials = probe.schedule(0, scale=scale)
            fits[scale] = twin.TwinFit(trials, people=TRAIN, seed=int(scale * 10), pool=pool)
            found_by_scale[scale] = list(pool.map(probe_job, [(p, trials, seed_of(i, 1), None)
                                                              for i, p in enumerate(test)], chunksize=8))
            print(f"scale {scale}: trained and tested, {time.perf_counter() - t0:.0f} s", flush=True)

        fit, trials, found = fits[1.0], probe.schedule(0), found_by_scale[1.0]
        est, results["settings"] = setting_scores(fit, test, found)
        for n, r in results["settings"].items():
            print(f"  {n:12s} R2 {r['R2']:5.2f}  range holds truth {r['range holds the truth']:.0%}", flush=True)

        people = test[:BCI_PEOPLE]
        truth = person_sessions(pool, people, 10)
        repeat = person_sessions(pool, people, 11)
        twins = [fit.person(s) for s in found[:BCI_PEOPLE]]
        twin_bits = person_sessions(pool, twins, 12)
        generic_bits = {g: person_sessions(pool, [None] * BCI_PEOPLE, 12, generic=kw) for g, kw in generic.items()}
        results["prediction"] = prediction_scores(truth, repeat, twin_bits, generic_bits)
        print(f"predictions done, {time.perf_counter() - t0:.0f} s", flush=True)
        for name, row in results["prediction"].items():
            print(f"  {name}: {json.dumps({k: round(v, 3) for k, v in row.items()})}", flush=True)

        jobs = [(d_person, d, f, seed_of(i, 13, c, k), None, None)
                for i, s in enumerate(found[:BCI_PEOPLE])
                for k, d_person in enumerate(fit.draws(s, DRAWS, seed=seed_of(i, 14)))
                for c, (d, f) in enumerate(CONDITIONS)]
        draws = np.array(bci_runs(pool, jobs)).reshape(BCI_PEOPLE, DRAWS, len(CONDITIONS))
        coverage = {}
        for c, (d, f) in enumerate(CONDITIONS):
            low, high = np.quantile(draws[:, :, c], [0.05, 0.95], axis=1)
            sessions = truth[:, c]
            inside = (sessions >= low[:, None] - 1e-12) & (sessions <= high[:, None] + 1e-12)
            coverage[f"{d}{', ' + f if f else ''}"] = {"90% range holds a real session": float(inside.mean()),
                                                       "range width bits/s": float(np.median(high - low))}
        results["prediction ranges"] = coverage
        print(f"prediction ranges: {coverage}", flush=True)

        results["game length"] = {}
        for scale in SCALES:
            _, scores = setting_scores(fits[scale], test, found_by_scale[scale])
            twins = [fits[scale].person(s) for s in found_by_scale[scale][:BCI_PEOPLE]]
            bits = twin_bits if scale == 1.0 else person_sessions(pool, twins, 12)
            results["game length"][str(scale)] = {
                "trials": len(probe.schedule(0, scale=scale)), "settings R2": {n: r["R2"] for n, r in scores.items()},
                "prediction": prediction_scores(truth, repeat, bits)}
            print(f"scale {scale}: {json.dumps({n: round(r['R2'], 2) for n, r in scores.items()})}", flush=True)

        check_well = model_check(pool, fit, found[:BCI_PEOPLE], trials, 20)
        scores = np.array([c["score"] for c in check_well])
        cut = float(np.quantile(scores[: BCI_PEOPLE // 2], 0.95))
        results["model check"] = {"threshold (95th percentile, first half of the well-fit people)": cut,
                                  "flagged, second half of the well-fit people": float(
                                      np.mean(scores[BCI_PEOPLE // 2:] > cut))}

        results["people who don't fit the model"] = {}
        for i, (kind, group) in enumerate(odd.items()):
            found_odd = list(pool.map(probe_job, [(p, trials, seed_of(j, 30 + i), kind) for j, p in enumerate(group)],
                                      chunksize=4))
            _, scores_odd = setting_scores(fit, group, found_odd)
            truth_odd = person_sessions(pool, group, 40 + i, kind=kind)
            twins_odd = [fit.person(s) for s in found_odd]
            twin_odd = person_sessions(pool, twins_odd, 60 + i)
            checks = model_check(pool, fit, found_odd, trials, 80 + i)
            worst = {}
            for c in checks:
                for name, _ in c["worst"][:3]:
                    worst[name] = worst.get(name, 0) + 1
            results["people who don't fit the model"][kind] = {
                "settings R2": {n: r["R2"] for n, r in scores_odd.items()},
                "prediction": prediction_scores(truth_odd, None, twin_odd),
                "flagged by the model check": float(np.mean([c["score"] > cut for c in checks])),
                "most surprising measurements": sorted(worst.items(), key=lambda kv: -kv[1])[:5]}
            row = results["people who don't fit the model"][kind]
            errors = {k: (round(v["truth mean bits/s"], 2), round(v["twin error (median |twin - truth|)"], 3))
                      for k, v in row["prediction"].items()}
            print(f"{kind}: flagged {row['flagged by the model check']:.0%}, (truth, twin error) {errors}", flush=True)

    results["passed"] = passed(results)
    results["minutes"] = (time.perf_counter() - t0) / 60
    OUT.write_text(json.dumps(results, indent=1))
    print(json.dumps(results["passed"], indent=1))
    return 0


def passed(results):
    low, high = CRITERIA["every setting's 90% range holds the truth for this share of test people"]
    out = {"ranges": {n: low <= r["range holds the truth"] <= high for n, r in results["settings"].items()}}
    floor_ratio = CRITERIA["twin's bits/s error, at most this many times the noise floor"]
    generic_share = CRITERIA["twin's bits/s error, at most this share of the generic user's"]
    for name, row in results["prediction"].items():
        err = row["twin error (median |twin - truth|)"]
        out[name] = {"near the noise floor": err <= floor_ratio * row["noise floor (median |repeat - truth|)"],
                     "beats the generic users": all(err <= generic_share * row[k] for k in row if k.startswith("generic"))}
    out["model check"] = results["model check"]["flagged, second half of the well-fit people"] <= CRITERIA[
        "model check flags at most this share of people who fit the model"]
    return out


if __name__ == "__main__":
    sys.exit(main())
