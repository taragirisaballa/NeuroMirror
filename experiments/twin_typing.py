import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from twin_limits import CRITERIA, DEVICE, GENERIC  # noqa: E402
from twin_recovery import rank_corr  # noqa: E402

from neuromirror import probe, twin  # noqa: E402
from neuromirror.simulator import MAX_SPEED  # noqa: E402
from neuromirror.twin import seed_of  # noqa: E402
from neuromirror.user import SimulatedUser  # noqa: E402

OUT = Path("results/twin_typing.json")
TRAINED = Path("data/twin/trackpad.npz")
WORKERS = 9
PEOPLE = 100
CONDITIONS = tuple(twin.TYPING)
SESSIONS = twin.SESSIONS


def typed(pool, people, tag):
    jobs = [(p, c, seed_of(tag, i, j, k), DEVICE, twin.SESSION_S, SimulatedUser, MAX_SPEED)
            for i, p in enumerate(people) for j, c in enumerate(CONDITIONS) for k in range(SESSIONS)]
    return np.array(list(pool.map(twin.condition_session, jobs, chunksize=4))).reshape(len(people), -1, SESSIONS)


def generic_session(job):
    kw, condition, seed = job
    decoder, grid, typing = twin.TYPING[condition]
    user = SimulatedUser(dt=twin.DT, rng=np.random.default_rng(seed), **kw)
    player = twin.Device(user, DEVICE["rate"], DEVICE["pixel"], DEVICE["stale"], np.random.default_rng([seed, 5]))
    return twin.run_session(player, twin.WORKER[grid], decoder, seed, twin.SESSION_S,
                            typing=typing)["characters per minute"]


def main():
    began = time.time()
    fit = twin.TwinFit.load(TRAINED)
    people = twin.draw(np.random.default_rng(41), PEOPLE)
    results = {"people": PEOPLE, "session s": twin.SESSION_S, "sessions": SESSIONS, "draws": twin.DRAWS,
               "criteria": {k: v for k, v in CRITERIA.items() if "twin's" in k}, "conditions": {}}
    low, high = CRITERIA["the twin's 90% prediction range holds a real session for this share of sessions"]
    with ProcessPoolExecutor(WORKERS, initializer=twin.start_worker) as pool:
        found = twin.play_many(people, probe.schedule(0), [seed_of(50, i) for i in range(PEOPLE)], pool=pool,
                               device=DEVICE)
        truth, repeat = typed(pool, people, 60), typed(pool, people, 70)
        generic = {}
        for name, kw in GENERIC.items():
            jobs = [(kw, c, seed_of(80, i, j, k)) for i in range(PEOPLE) for j, c in enumerate(CONDITIONS)
                    for k in range(SESSIONS)]
            generic[name] = np.array(list(pool.map(generic_session, jobs, chunksize=4))).reshape(PEOPLE, -1, SESSIONS)
        predictions = [twin.predict(fit, s, pool, CONDITIONS, seed=seed_of(90, i)) for i, s in enumerate(found)]
    for j, c in enumerate(CONDITIONS):
        t, again = truth[:, j].mean(axis=1), repeat[:, j].mean(axis=1)
        guess = np.array([p[c]["characters per minute"] for p in predictions])
        lows, highs = (np.array([p[c][k] for p in predictions])[:, None] for k in ("low", "high"))
        held = float(np.mean((truth[:, j] >= lows - 1e-12) & (truth[:, j] <= highs + 1e-12)))
        scoring = t > 0
        row = {"truth mean": float(t.mean()), "best person": float(t.max()),
               "people typing nothing": float(np.mean(~scoring)),
               "twin error (median)": float(np.median(np.abs(guess - t))),
               "noise floor (median)": float(np.median(np.abs(again - t))),
               "rank correlation": float(rank_corr(guess, t)),
               "twin error among people who type (mean)": float(np.abs(guess - t)[scoring].mean()),
               "noise floor among people who type (mean)": float(np.abs(again - t)[scoring].mean()),
               "agree on who types nothing": float(np.mean(scoring == (guess > 0))),
               "90% range holds a real session": held, "median range width": float(np.median(highs - lows)),
               **{f"{g} error (median)": float(np.median(np.abs(v[:, j].mean(axis=1) - t))) for g, v in generic.items()}}
        error = row["twin error (median)"]
        row["passed"] = {
            "near the noise floor": error <= CRITERIA["twin's bits/s error, at most this many times the noise floor"]
            * row["noise floor (median)"],
            "beats the generic users": all(
                error <= CRITERIA["twin's bits/s error, at most this share of the generic user's"]
                * row[f"{g} error (median)"] for g in generic),
            "range holds": low <= held <= high}
        row["per person"] = {"truth": truth[:, j].tolist(), "twin": guess.tolist(),
                             "low": lows[:, 0].tolist(), "high": highs[:, 0].tolist()}
        results["conditions"][c] = row
        print(c)
        for k, v in row.items():
            if k != "per person":
                print(f"  {k}: {v if isinstance(v, dict) else round(v, 3)}")
    results["minutes"] = (time.time() - began) / 60
    OUT.write_text(json.dumps(results, indent=1))
    print(f"{results['minutes']:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
