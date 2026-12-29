import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from twin_recovery import CRITERIA, GAME, prediction_scores, rank_corr, seed_of, setting_scores  # noqa: E402

from neuromirror import mc_rtt, probe, twin  # noqa: E402
from neuromirror.closed_loop import ClosedLoop  # noqa: E402
from neuromirror.loop_faults import Fault, MissedSpikes  # noqa: E402
from neuromirror.simulator import ADAPT_S, START, TARGETS, WORKSPACE, Calibration, user_params  # noqa: E402
from neuromirror.tasks import GridTask, grid_sequence  # noqa: E402
from neuromirror.user import SimulatedUser  # noqa: E402

OUT = Path("results/twin_fixes.json")
WORKERS = 10
TRAIN = 4000
PEOPLE = 100
GROUP = 30
SESSION_S = 120
SESSIONS = 3
CHECK_GAMES = 10
SENSITIVITY_SEEDS = 5
CONDITIONS = (("wiener", None), ("kalman", None), ("wiener", "30% missed spikes"))
TRACKPAD = {"rate": 60.0, "pixel": 0.12 / 720, "stale": 0.2}
TYPICAL = {"reaction": 0.3, "reaction_sd": 0.05, "correction": 0.15, "delay": 0.12, "omega": 8.2, "zeta": 1.03,
           "aim": 0.15, "aim_tau": 0.2, "noise": 0.2, "tremor": 0.1, "max_speed": 0.44, "adapt": 15.0, "effort": 1.5,
           "share": 1.0, "lapse": 0.0}

cal = None


def start():
    global cal
    cal = Calibration(mc_rtt.fit_encoder(), seed=0, grid=4)
    cal.prepare()


def bci_job(job):
    person, decoder, fault, seed, device, generic = job
    broken = {"30% missed spikes": MissedSpikes(0.3)}[fault] if fault else Fault()
    if generic is not None:
        user = SimulatedUser(dt=twin.DT, rng=np.random.default_rng(seed), **generic)
        if device is not None:
            user = twin.Device(user, device["rate"], device["pixel"], device["stale"], np.random.default_rng([seed, 5]))
    else:
        user = twin.make_player(person, seed, device=device)
    loop = ClosedLoop(user, cal.encoder.live(np.random.default_rng([seed, 1])),
                      GridTask(grid_sequence(seed, cal.grid, TARGETS), n=cal.grid, spacing=WORKSPACE / cal.grid,
                               dt=twin.DT), START, decoder=cal.chain(decoder).live(), fault=broken,
                      fault_rng=np.random.default_rng([seed, 9]), keep_log=False)
    loop.run(int(round(SESSION_S / twin.DT)))
    return loop.task.score()["bits per second"]


def belief_job(job):
    window, seed = job
    rng = np.random.default_rng(seed)
    user = SimulatedUser(dt=twin.DT, rng=rng, **{**twin.settings(TYPICAL), "adapt": window})
    loop = ClosedLoop(user, cal.encoder.live(rng), GridTask(grid_sequence(seed, 4, TARGETS), n=4, spacing=0.03,
                                                             dt=twin.DT), START, decoder=cal.chain("wiener").live(),
                      keep_log=False)
    marks = {}
    for k in range(int(round(SESSION_S / twin.DT))):
        loop.step()
        if k + 1 in (500, 1500, 3000, 6000):
            b = user.belief()
            marks[f"{(k + 1) * twin.DT:.0f} s"] = {"gain diagonal": float(np.mean(np.diag(np.array(b["gain"])))),
                                                "lag ms": b["lag_s"] * 1000}
    return {"bits per second": loop.task.score()["bits per second"], "belief": marks}


def probe_job(job):
    person, trials, seed, device = job
    return twin.summaries(probe.play(twin.make_player(person, seed, device=device), trials))


def sessions(pool, people, tag, device, generic=None):
    jobs = [(p, d, f, seed_of(i, tag, c, k), device, generic)
            for i, p in enumerate(people) for c, (d, f) in enumerate(CONDITIONS) for k in range(SESSIONS)]
    return np.array(list(pool.map(bci_job, jobs, chunksize=4))).reshape(len(people), len(CONDITIONS), SESSIONS)


def which_settings_matter(pool):
    rows = [("typical", TYPICAL)]
    for name, (low, high, _) in twin.PRIOR.items():
        rows += [(f"{name} {low:g}", {**TYPICAL, name: low}), (f"{name} {high:g}", {**TYPICAL, name: high})]
    jobs = [(p, d, f, seed_of(300, c, k), None, None) for _, p in rows for c, (d, f) in enumerate(CONDITIONS)
            for k in range(SENSITIVITY_SEEDS)]
    bits = np.array(list(pool.map(bci_job, jobs, chunksize=4))).reshape(len(rows), len(CONDITIONS), SENSITIVITY_SEEDS)
    out = {}
    for (label, _), b in zip(rows, bits):
        out[label] = {f"{d}{', ' + f if f else ''}": {"bits per second": float(b[c].mean()),
                                                      "standard error": float(b[c].std() / np.sqrt(len(b[c])))}
                      for c, (d, f) in enumerate(CONDITIONS)}
    generic = {"not learning (step 22 user, typical settings)": {**twin.settings(TYPICAL), "adapt": 0.0},
               "learning window 300 s": {**twin.settings(TYPICAL), "adapt": 300.0}}
    for label, kw in generic.items():
        jobs = [(None, "wiener", None, seed_of(300, 0, k), None, kw) for k in range(SENSITIVITY_SEEDS)]
        b = np.array(list(pool.map(bci_job, jobs)))
        out[label] = {"wiener": {"bits per second": float(b.mean()), "standard error": float(b.std() / np.sqrt(len(b)))}}
    beliefs = {f"window {w:g} s": pool.submit(belief_job, (w, 300)).result() for w in (15.0, 60.0, 300.0)}
    return out, beliefs


def model_check(pool, fit, found, trials, tag, device):
    jobs = [(fit.person(s), trials, seed_of(i, tag, g), device) for i, s in enumerate(found) for g in range(CHECK_GAMES)]
    games = list(pool.map(probe_job, jobs, chunksize=8))
    return [twin.surprise(s, games[i * CHECK_GAMES:(i + 1) * CHECK_GAMES], fit.keys)["score"]
            for i, s in enumerate(found)]


def main():
    t0 = time.perf_counter()
    trials = probe.schedule(0, **GAME)
    results = {"criteria": CRITERIA, "prior": {k: list(v) for k, v in twin.PRIOR.items()}, "train people": TRAIN,
               "trackpad": TRACKPAD, "session s": SESSION_S, "sessions": SESSIONS,
               "conditions": [list(c) for c in CONDITIONS]}
    groups = {"everyone (all 15 settings drawn)": twin.draw(np.random.default_rng(37), PEOPLE),
              "learning that stops halfway (share 0.5)": [
                  {**p, "share": 0.5} for p in twin.draw(np.random.default_rng([37, 1]), GROUP)],
              "attention lapses (1 in 10 targets)": [
                  {**p, "lapse": 0.1} for p in twin.draw(np.random.default_rng([37, 2]), GROUP)]}
    generic = {"generic user (step 22)": user_params(),
               "generic adapting user (step 34)": {**user_params(), "adapt": ADAPT_S}}

    with ProcessPoolExecutor(WORKERS, initializer=start) as pool:
        results["which settings matter"], results["slow learner beliefs"] = which_settings_matter(pool)
        print(f"sensitivity done, {time.perf_counter() - t0:.0f} s", flush=True)
        for label, row in results["which settings matter"].items():
            print(f"  {label:32s} " + "  ".join(f"{k} {v['bits per second']:.2f}" for k, v in row.items()), flush=True)
        print(json.dumps(results["slow learner beliefs"]), flush=True)

        fits = {"trained without the device": twin.TwinFit(trials, people=TRAIN, seed=37, pool=pool),
                "trained on the trackpad": twin.TwinFit(trials, people=TRAIN, seed=38, pool=pool, device=TRACKPAD)}
        print(f"trained, {time.perf_counter() - t0:.0f} s", flush=True)

        results["groups"], per_person = {}, {}
        for g, (label, people) in enumerate(groups.items()):
            found = list(pool.map(probe_job, [(p, trials, seed_of(i, 50 + g), TRACKPAD) for i, p in enumerate(people)],
                                  chunksize=8))
            truth = sessions(pool, people, 60 + g, TRACKPAD)
            repeat = sessions(pool, people, 70 + g, TRACKPAD)
            base = {k: sessions(pool, [None] * len(people), 80 + g, TRACKPAD, generic=kw) for k, kw in generic.items()}
            row = {}
            for f, (name, fit) in enumerate(fits.items()):
                twins = [fit.person(s) for s in found]
                bits = sessions(pool, twins, 80 + g, TRACKPAD)
                est, scores = setting_scores(fit, people, found)
                row[name] = {"settings": scores, "prediction": prediction_scores(truth, repeat, bits, base)}
                if name == "trained on the trackpad":
                    per_person[label] = {"true": people, "estimate": [fit.person(s) for s in found],
                                         "truth bits": truth.tolist(), "twin bits": bits.tolist()}
                    checks = model_check(pool, fit, found, trials, 90 + g, TRACKPAD)
                    if g == 0:
                        cut = float(np.quantile(checks[: PEOPLE // 2], 0.95))
                        results["model check threshold"] = cut
                        row[name]["model check flags"] = float(np.mean(np.array(checks[PEOPLE // 2:]) > cut))
                    else:
                        row[name]["model check flags"] = float(np.mean(np.array(checks) > results["model check threshold"]))
            results["groups"][label] = row
            print(f"{label}, {time.perf_counter() - t0:.0f} s", flush=True)
            for name, r in row.items():
                print(f"  {name}: " + json.dumps({k: (round(v["twin error (median |twin - truth|)"], 3),
                                                      round(v["noise floor (median |repeat - truth|)"], 3))
                                                  for k, v in r["prediction"].items()}), flush=True)

    results["what drives the twin's error"] = drivers(per_person["everyone (all 15 settings drawn)"])
    results["per person"] = per_person
    results["passed"] = passed(results)
    results["minutes"] = (time.perf_counter() - t0) / 60
    OUT.write_text(json.dumps(results, indent=1))
    print(json.dumps(results["passed"], indent=1))
    print(json.dumps(results["what drives the twin's error"], indent=1))
    return 0


def drivers(people):
    truth, bits = np.array(people["truth bits"]), np.array(people["twin bits"])
    out = {}
    for c, (d, f) in enumerate(CONDITIONS):
        error = np.abs(bits[:, c].mean(axis=1) - truth[:, c].mean(axis=1))
        out[f"{d}{', ' + f if f else ''}"] = {
            name: float(rank_corr(error, np.abs([twin.to_unit(name, e[name]) - twin.to_unit(name, t[name])
                                                 for t, e in zip(people["true"], people["estimate"])])))
            for name in twin.NAMES}
    return out


def passed(results):
    low, high = CRITERIA["every setting's 90% range holds the truth for this share of test people"]
    row = results["groups"]["everyone (all 15 settings drawn)"]["trained on the trackpad"]
    out = {"ranges": {n: low <= r["range holds the truth"] <= high for n, r in row["settings"].items()}}
    for label, group in results["groups"].items():
        p = group["trained on the trackpad"]["prediction"]
        out[label] = {}
        for name, r in p.items():
            err = r["twin error (median |twin - truth|)"]
            out[label][name] = {
                "near the noise floor": err <= CRITERIA["twin's bits/s error, at most this many times the noise floor"]
                * r["noise floor (median |repeat - truth|)"],
                "beats the generic users": all(err <= CRITERIA["twin's bits/s error, at most this share of the generic user's"]
                                               * r[k] for k in r if k.startswith("generic"))}
    out["model check"] = row["model check flags"] <= CRITERIA[
        "model check flags at most this share of people who fit the model"]
    return out


if __name__ == "__main__":
    sys.exit(main())
