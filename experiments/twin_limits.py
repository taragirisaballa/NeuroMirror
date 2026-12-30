import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from twin_recovery import ODD, rank_corr, setting_scores  # noqa: E402

from neuromirror import mc_rtt, probe, twin  # noqa: E402
from neuromirror.closed_loop import ClosedLoop  # noqa: E402
from neuromirror.loop_faults import Fault, MissedSpikes  # noqa: E402
from neuromirror.simulator import ADAPT_S, MAX_SPEED, START, TARGETS, WORKSPACE, Calibration, user_params  # noqa: E402
from neuromirror.tasks import GridTask, grid_sequence  # noqa: E402
from neuromirror.twin import seed_of  # noqa: E402
from neuromirror.user import SimulatedUser  # noqa: E402

OUT = Path("results/twin_limits.json")
WORKERS = 10
TRAIN = 8000
CURVE = (2000, 4000, 8000)
PEOPLE = 100
GROUP = 30
DEVICE = twin.DEVICES["trackpad"]
CONDITIONS = tuple(twin.CONDITIONS)
SESSIONS = twin.SESSIONS

CRITERIA = {
    "every setting's 90% range holds the truth for this share of test people": (0.85, 0.95),
    "a range narrower than this share of its prior on average only has to reach the lower bound": 0.05,
    "twin's bits/s error, at most this many times the noise floor": 1.5,
    "twin's bits/s error, at most this share of the generic user's": 0.5,
    "the twin's 90% prediction range holds a real session for this share of sessions": (0.85, 0.95),
    "model check flags at most this share of people who fit the model": 0.10,
}
GENERIC = {"generic user (step 22)": user_params(),
           "generic adapting user (step 34)": {**user_params(), "adapt": ADAPT_S}}


def generic_session(job):
    kw, condition, seed, seconds = job
    decoder, grid, fault = twin.CONDITIONS[condition]
    cal = twin.WORKER[grid]
    user = SimulatedUser(dt=twin.DT, rng=np.random.default_rng(seed), **kw)
    player = twin.Device(user, DEVICE["rate"], DEVICE["pixel"], DEVICE["stale"], np.random.default_rng([seed, 5]))
    return twin.run_session(player, cal, decoder, seed, seconds, fault(cal.n_units))["bits per second"]


def sessions(pool, people, tag, cls=SimulatedUser, limit=MAX_SPEED):
    jobs = [(p, c, seed_of(tag, i, j, k), DEVICE, twin.SESSION_S, cls, limit)
            for i, p in enumerate(people) for j, c in enumerate(CONDITIONS) for k in range(SESSIONS)]
    bits = list(pool.map(twin.condition_session, jobs, chunksize=4))
    return np.array(bits).reshape(len(people), len(CONDITIONS), SESSIONS)


def generic_sessions(pool, n, tag, kw):
    jobs = [(kw, c, seed_of(tag, i, j, k), twin.SESSION_S)
            for i in range(n) for j, c in enumerate(CONDITIONS) for k in range(SESSIONS)]
    return np.array(list(pool.map(generic_session, jobs, chunksize=4))).reshape(n, len(CONDITIONS), SESSIONS)


def probe_summaries(pool, people, trials, tag, cls=SimulatedUser):
    return twin.play_many(people, trials, [seed_of(tag, i) for i in range(len(people))], pool=pool, cls=cls,
                          device=DEVICE)


def prediction_scores(truth, repeat, twin_bits, generic=None):
    out = {}
    for j, c in enumerate(CONDITIONS):
        t = truth[:, j].mean(axis=1)
        row = {"truth mean bits/s": float(t.mean()), "people scoring zero": float(np.mean(t == 0)),
               "twin error (median |twin - truth|)": float(np.median(np.abs(twin_bits[:, j].mean(axis=1) - t))),
               "rank correlation twin vs truth": float(rank_corr(twin_bits[:, j].mean(axis=1), t)),
               "noise floor (median |repeat - truth|)": float(np.median(np.abs(repeat[:, j].mean(axis=1) - t)))}
        for g, bits in (generic or {}).items():
            row[f"{g} error"] = float(np.median(np.abs(bits[:, j].mean(axis=1) - t)))
        out[c] = row
    return out


def push_limit_scores(fit, people, found):
    i, k = fit.names.index("effort"), fit.names.index("max_speed")
    out = {}
    for label, cap in (("push limit", np.inf), ("push limit, capped like Drive mode", MAX_SPEED)):
        truth = np.array([min(p["effort"] * p["max_speed"], cap) for p in people])
        got = []
        for s in found:
            _, unit = fit.samples(s)
            got.append(np.median([min(twin.from_unit("effort", u[i]) * twin.from_unit("max_speed", u[k]), cap)
                                  for u in unit]))
        got = np.array(got)
        out[label] = {"R2": float(1 - np.sum((got - truth) ** 2) / np.sum((truth - truth.mean()) ** 2)),
                      "median error m/s": float(np.median(np.abs(got - truth)))}
    return out


def coverage(truth, predictions):
    out = {}
    for j, c in enumerate(CONDITIONS):
        low = np.array([p[c]["low"] for p in predictions])
        high = np.array([p[c]["high"] for p in predictions])
        inside = (truth[:, j] >= low[:, None] - 1e-12) & (truth[:, j] <= high[:, None] + 1e-12)
        out[c] = {"90% range holds a real session": float(inside.mean()),
                  "median range width bits/s": float(np.median(high - low))}
    return out


def main():
    t0 = time.perf_counter()

    def note(text):
        print(f"[{(time.perf_counter() - t0) / 60:5.1f} min] {text}", flush=True)

    trials = probe.schedule(0)
    without = probe.schedule(0, blocks=probe.BLOCKS[:8])
    results = {"criteria": CRITERIA, "prior": {k: list(v) for k, v in twin.PRIOR.items()}, "train people": list(CURVE),
               "device": DEVICE, "hand limit m/s": MAX_SPEED, "session s": twin.SESSION_S, "sessions": SESSIONS,
               "draws": twin.DRAWS, "conditions": list(CONDITIONS), "game trials": len(trials),
               "game trials without the slow cursor block": len(without)}
    rng = np.random.default_rng(38)
    everyone = twin.draw(rng, PEOPLE)
    groups = {"everyone (all 15 settings drawn)": (everyone, SimulatedUser),
              "learning that stops halfway (share 0.5)": (
                  [{**p, "share": 0.5} for p in twin.draw(np.random.default_rng([38, 1]), GROUP)], SimulatedUser),
              "attention lapses (1 in 10 targets)": (
                  [{**p, "lapse": 0.1} for p in twin.draw(np.random.default_rng([38, 2]), GROUP)], SimulatedUser)}
    for g, kind in enumerate(("two learning speeds", "getting tired", "moving in bursts")):
        groups[kind] = (twin.draw(np.random.default_rng([38, 3 + g]), GROUP), ODD[kind])

    with ProcessPoolExecutor(WORKERS, initializer=twin.start_worker) as pool:
        people, found = twin.training_players(trials, TRAIN, seed=38, pool=pool, device=DEVICE)
        note(f"{TRAIN} training players")
        fits = {n: twin.TwinFit.from_players(trials, people[:n], found[:n], device=DEVICE) for n in CURVE}
        main_fit = fits[TRAIN]
        note("fits")
        main_fit.calibrate_check(pool=pool)
        note("model check limit")
        people_a, found_a = twin.training_players(without, CURVE[1], seed=39, pool=pool, device=DEVICE)
        ablation = twin.TwinFit.from_players(without, people_a, found_a, device=DEVICE)
        results["model check limit"] = main_fit.surprise_limit
        note(f"trained; model check limit {main_fit.surprise_limit:.2f}")

        results["groups"], per_person = {}, {}
        for g, (label, (members, cls)) in enumerate(groups.items()):
            found_g = probe_summaries(pool, members, trials, 50 + g, cls)
            truth = sessions(pool, members, 60 + g, cls)
            repeat = sessions(pool, members, 70 + g, cls)
            generic = {k: generic_sessions(pool, len(members), 80 + g, kw) for k, kw in GENERIC.items()}
            note(f"{label}: probe games, real and repeat sessions, generic users")
            draws = twin.DRAWS if g == 0 else 0
            predictions = [twin.predict(main_fit, s, pool, CONDITIONS, draws=draws, seconds=twin.SESSION_S,
                                        seed=seed_of(90 + g, i))
                           for i, s in enumerate(found_g)]
            note(f"{label}: twin predictions")
            bits = np.array([[p[c]["sessions"] for c in CONDITIONS] for p in predictions])
            _, scores = setting_scores(main_fit, members, found_g)
            checks = main_fit.surprises(found_g, seed=100 + g, pool=pool)
            row = {"settings": scores, "push limit": push_limit_scores(main_fit, members, found_g),
                   "prediction": prediction_scores(truth, repeat, bits, generic),
                   "model check flags": float(np.mean([c["score"] > main_fit.surprise_limit for c in checks]))}
            if g == 0:
                row["prediction ranges"] = coverage(truth, predictions)
                no_limit = sessions(pool, members, 60 + g, cls, limit=None)
                row["truth without the hand limit"] = {
                    c: {"mean bits/s": float(no_limit[:, j].mean()), "with the limit": float(truth[:, j].mean())}
                    for j, c in enumerate(CONDITIONS)}
                row["training size"] = {}
                for n in CURVE[:-1]:
                    fit_n = fits[n]
                    point = [twin.predict(fit_n, s, pool, CONDITIONS, draws=0, seconds=twin.SESSION_S,
                                          seed=seed_of(110, n, i))
                             for i, s in enumerate(found_g)]
                    _, scores_n = setting_scores(fit_n, members, found_g)
                    row["training size"][str(n)] = {
                        "settings R2": {k: v["R2"] for k, v in scores_n.items()},
                        "prediction": prediction_scores(
                            truth, repeat, np.array([[p[c]["sessions"] for c in CONDITIONS] for p in point]))}
                row["training size"][str(TRAIN)] = {"settings R2": {k: v["R2"] for k, v in scores.items()},
                                                    "prediction": row["prediction"]}
                found_a_g = probe_summaries(pool, members, without, 50 + g)
                point = [twin.predict(ablation, s, pool, CONDITIONS, draws=0, seconds=twin.SESSION_S,
                                      seed=seed_of(120, i))
                         for i, s in enumerate(found_a_g)]
                _, scores_a = setting_scores(ablation, members, found_a_g)
                row["without the slow cursor block"] = {
                    "train people": CURVE[1], "settings R2": {k: v["R2"] for k, v in scores_a.items()},
                    "push limit": push_limit_scores(ablation, members, found_a_g),
                    "prediction": prediction_scores(
                        truth, repeat, np.array([[p[c]["sessions"] for c in CONDITIONS] for p in point]))}
                per_person = {"true": members, "estimate": [main_fit.person(s) for s in found_g],
                              "truth bits": truth.tolist(), "twin bits": bits.tolist()}
            results["groups"][label] = row
            note(label)
            for c, r in row["prediction"].items():
                print(f"    {c:28s} twin {r['twin error (median |twin - truth|)']:.3f}  floor "
                      f"{r['noise floor (median |repeat - truth|)']:.3f}  zero {r['people scoring zero']:.2f}",
                      flush=True)
            print(f"    model check flags {row['model check flags']:.2f}", flush=True)

    results["what drives the twin's error"] = drivers(per_person)
    results["per person"] = per_person
    results["passed"] = passed(results)
    results["minutes"] = (time.perf_counter() - t0) / 60
    OUT.write_text(json.dumps(results, indent=1))
    print(json.dumps(results["passed"], indent=1))
    return 0


def drivers(people):
    truth, bits = np.array(people["truth bits"]), np.array(people["twin bits"])
    out = {}
    for j, c in enumerate(CONDITIONS):
        error = np.abs(bits[:, j].mean(axis=1) - truth[:, j].mean(axis=1))
        out[c] = {name: float(rank_corr(error, np.abs([twin.to_unit(name, e[name]) - twin.to_unit(name, t[name])
                                                       for t, e in zip(people["true"], people["estimate"])])))
                  for name in twin.NAMES}
    return out


def passed(results):
    low, high = CRITERIA["every setting's 90% range holds the truth for this share of test people"]
    narrow = CRITERIA["a range narrower than this share of its prior on average only has to reach the lower bound"]
    everyone = results["groups"]["everyone (all 15 settings drawn)"]
    out = {"ranges": {n: low <= r["range holds the truth"] <= (1.0 if r["range width (share of prior)"] < narrow
                                                                 else high)
                      for n, r in everyone["settings"].items()}}
    for label, group in results["groups"].items():
        out[label] = {}
        for c, r in group["prediction"].items():
            err = r["twin error (median |twin - truth|)"]
            out[label][c] = {
                "near the noise floor": err <= CRITERIA["twin's bits/s error, at most this many times the noise floor"]
                * r["noise floor (median |repeat - truth|)"],
                "beats the generic users": all(err <= CRITERIA["twin's bits/s error, at most this share of the generic "
                                                               "user's"] * r[k] for k in r if k.startswith("generic"))}
    low, high = CRITERIA["the twin's 90% prediction range holds a real session for this share of sessions"]
    out["prediction ranges"] = {c: low <= r["90% range holds a real session"] <= high
                                for c, r in everyone["prediction ranges"].items()}
    out["model check"] = everyone["model check flags"] <= CRITERIA[
        "model check flags at most this share of people who fit the model"]
    return out


def learned_gains(seeds=3, seconds=120):
    from twin_fixes import TYPICAL

    cal = Calibration(mc_rtt.fit_encoder(), seed=0, grid=4)
    cal.prepare()
    out = {}
    for decoder in ("wiener", "kalman"):
        for fault in (None, 0.3):
            gains = []
            for seed in range(seeds):
                user = twin.make_user(TYPICAL, np.random.default_rng(seed))
                loop = ClosedLoop(user, cal.encoder.live(np.random.default_rng([seed, 1])),
                                  GridTask(grid_sequence(seed, 4, TARGETS), n=4, spacing=WORKSPACE / 4, dt=twin.DT),
                                  START, decoder=cal.chain(decoder).live(),
                                  fault=MissedSpikes(fault) if fault else Fault(),
                                  fault_rng=np.random.default_rng([seed, 9]), keep_log=False)
                loop.run(int(round(seconds / twin.DT)))
                gains.append(float(np.mean(np.diag(np.array(user.belief()["gain"])))))
            out[f"{decoder}{', 30% missed spikes' if fault else ''}"] = gains
    return out


def scorers(results):
    people = results["per person"]
    truth, bits = np.array(people["truth bits"]), np.array(people["twin bits"])
    out = {}
    for j, c in enumerate(results["conditions"]):
        t, b = truth[:, j].mean(axis=1), bits[:, j].mean(axis=1)
        scoring = t > 0
        noise = truth[:, j].std(axis=1, ddof=1) / np.sqrt(truth.shape[2])
        out[c] = {"agree on who scores zero": float(np.mean(scoring == (b > 0))),
                  "people who score": int(scoring.sum()),
                  "their twin error (mean |twin - truth|)": float(np.mean(np.abs(b - t)[scoring])),
                  "their expected noise floor (mean |repeat - truth|)": float(
                      np.mean(noise[scoring]) * 2 / np.sqrt(np.pi))}
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["--gains"]:
        for c, gains in learned_gains().items():
            print(f"{c:28s} learned gain per seed: " + ", ".join(f"{g:.3f}" for g in gains))
        sys.exit(0)
    if sys.argv[1:] == ["--scorers"]:
        for c, row in scorers(json.loads(OUT.read_text())).items():
            print(f"{c:28s} " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                         for k, v in row.items()))
        sys.exit(0)
    sys.exit(main())
