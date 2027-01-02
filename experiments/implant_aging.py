import datetime
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from neuromirror import electrodes, mc_rtt
from neuromirror.encoding import kinematic_features
from neuromirror.kinematics import WienerFilter, r2
from neuromirror.loop_faults import SPIKE_SHRINK, ImplantAge, aged

FOLDER = electrodes.PATH.parent
TRAIN = 0.75
MONTH = 30.44
TUNED = 0.08
GAPS = ((0, 15), (15, 60), (60, 120), (120, 180), (180, 240))
SETTLED_DAYS = 45
SAME_PAUSE_MS = 0.5
SHARES, LOUDNESS = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6), (0.0, 0.3, 0.6, 0.9)
SEEDS = range(6)
MATCHED = {"log rate change, sd": 0.1, "old decoder R2, rates rescaled": 0.05, "tuning strength correlation": 0.1}
CHECKED_MONTHS = (0.25, 1, 3, 6)
WORKERS = 8
ARRAY = RECORDING = None


def decoder(counts, velocity):
    return WienerFilter(history=10, alpha=10.0).fit([counts], [velocity])


def tuning(counts, velocity):
    lag = mc_rtt.LAG_BINS
    v, y = velocity[lag:], np.sqrt(counts[:-lag])
    X = np.column_stack([v, np.hypot(*v.T), np.ones(len(v))])
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    drive = X[:, :2] @ w[:2]
    spread = drive.std(axis=0) * y.std(axis=0)
    strength = ((drive - drive.mean(axis=0)) * (y - y.mean(axis=0))).mean(axis=0) / np.where(spread > 0, spread, np.inf)
    return np.arctan2(w[1], w[0]), strength


def session(path):
    rec = electrodes.load(path)
    counts, velocity = rec.crossings(), rec.velocity
    halves = [tuning(counts[part], velocity[part]) for part in (slice(0, len(counts) // 2), slice(len(counts) // 2, None))]
    sizes = [np.median(np.concatenate([rec.sizes[i] for i in np.flatnonzero(rec.channel == c)] or [[np.nan]]))
             for c in range(electrodes.CHANNELS)]
    day = datetime.datetime.strptime(path.stem.split("_")[1], "%Y%m%d").date()
    return {**described(counts, velocity), "day": day, "halves": halves, "sizes": np.array(sizes),
            "half rates": [h.mean(axis=0) / electrodes.DT for h in np.array_split(counts, 2)],
            "sorted neurons": int(rec.is_sorted.sum()), "pause": electrodes.lockout(rec) * 1000}


def described(counts, velocity):
    cut = int(TRAIN * len(counts))
    angle, strength = tuning(counts, velocity)
    model = decoder(counts[:cut], velocity[:cut])
    return {"counts": counts, "velocity": velocity, "cut": cut, "angle": angle, "strength": strength, "model": model,
            "rate": counts.mean(axis=0) / electrodes.DT,
            "own R2": float(r2(velocity[cut:], model.predict(counts[cut:])))}


def rescaled(new, old, cut):
    a, b = new[:cut], old
    return (new - a.mean(axis=0)) / np.maximum(a.std(axis=0), 1e-3) * b.std(axis=0) + b.mean(axis=0)


def compare(a, b):
    both = (a["rate"] > 1) & (b["rate"] > 1)
    change = np.log(b["rate"][both] / a["rate"][both])
    tuned = (a["strength"] > TUNED) & (b["strength"] > TUNED)
    turned = np.degrees(np.abs(np.angle(np.exp(1j * (b["angle"] - a["angle"])))))[tuned]
    cut = b["cut"]
    score = lambda x: float(r2(b["velocity"][cut:], a["model"].predict(x[cut:])))
    return {"log rate change, mean": float(change.mean()), "log rate change, sd": float(change.std()),
            "channels tuned both days": int(tuned.sum()), "direction change, median degrees": float(np.median(turned)),
            "direction changed over 45 degrees": float(np.mean(turned > 45)),
            "tuning strength correlation": float(np.corrcoef(a["strength"], b["strength"])[0, 1]),
            "old decoder R2": score(b["counts"]),
            "old decoder R2, rates rescaled": score(rescaled(b["counts"], a["counts"][: a["cut"]], cut)),
            "fresh decoder R2": b["own R2"]}


def real_pair(a, b):
    return {"from": str(a["day"]), "to": str(b["day"]), "months": (b["day"] - a["day"]).days / MONTH,
            "same recorder pause": bool(abs(a["pause"] - b["pause"]) < SAME_PAUSE_MS),
            "spike size ratio": float(np.nanmedian(b["sizes"] / a["sizes"])), **compare(a, b)}


def start(recording, array):
    global ARRAY, RECORDING
    RECORDING, ARRAY = recording, array


def simulated_day(seed, state):
    velocity = RECORDING.velocity
    lag = mc_rtt.LAG_BINS
    features = np.nan_to_num(kinematic_features(mc_rtt.shifted(velocity, lag), mc_rtt.shifted(RECORDING.position, lag),
                                                ARRAY.model.names))
    live = ARRAY.live(np.random.default_rng(seed))
    counts = np.zeros((len(features), electrodes.CHANNELS), dtype=np.int64)
    counts[:, ARRAY.used] = [live.step(row, **state) for row in features]
    return described(counts, velocity)


def simulated_pair(job):
    seed, settings = job
    fault = ImplantAge(len(ARRAY.channel), np.random.default_rng([41, seed]), **settings)
    return compare(simulated_day([42, seed], {}), simulated_day([43, seed], fault.array(0)))


def middle(rows, keys):
    return {k: float(np.median([r[k] for r in rows])) for k in keys}


def matched(pool, pairs, shrink):
    settled = [p for p in pairs if p["months"] * MONTH >= SETTLED_DAYS and p["same recorder pause"]]
    months = float(np.mean([p["months"] for p in settled]))
    target = middle(settled, MATCHED)
    grid = [{"shrink": float(np.exp(-shrink * months)), "replaced": share, "loudness": loud}
            for share in SHARES for loud in LOUDNESS]
    done = list(pool.map(simulated_pair, [(seed, g) for g in grid for seed in SEEDS]))
    rows = []
    for i, g in enumerate(grid):
        found = middle(done[i * len(SEEDS) : (i + 1) * len(SEEDS)], MATCHED)
        rows.append({**g, **found, "distance": float(np.sqrt(sum(((found[k] - target[k]) / w) ** 2 for k, w in MATCHED.items())))})
        print({k: round(v, 2) for k, v in rows[-1].items()}, flush=True)
    return {"pairs": len(settled), "months": months, "target": target, "grid": rows,
            "best": min(rows, key=lambda r: r["distance"])}


def within(s):
    (angle, strength), (again, strength2) = s["halves"]
    tuned = (strength > TUNED) & (strength2 > TUNED)
    a, b = s["half rates"]
    both = (a > 1) & (b > 1)
    return {"direction change, median degrees": float(np.degrees(np.median(np.abs(np.angle(np.exp(1j * (again - angle))))[tuned]))),
            "log rate change, sd": float(np.log(b[both] / a[both]).std())}


def curves(pairs):
    shrinking = lambda rows: -float(sum(p["months"] * np.log(p["spike size ratio"]) for p in rows)
                                    / sum(p["months"] ** 2 for p in rows))
    alike = [p for p in pairs if p["same recorder pause"]]
    months, sd = (np.array([p[k] for p in alike]) for k in ("months", "log rate change, sd"))
    best = None
    for scale in np.geomspace(0.02, 5, 200):
        shape = np.sqrt(1 - np.exp(-months / scale))
        top = float((shape * sd).sum() / (shape**2).sum())
        error = float(((sd - top * shape) ** 2).sum())
        if best is None or error < best[0]:
            best = (error, top, float(scale))
    return {"spikes shrink per month": shrinking(alike), "the same with every pair": shrinking(pairs), "log rate sd levels off at": best[1], "with a time constant of months": best[2]}


def main():
    began = time.time()
    days = []
    for path in sorted(FOLDER.glob("indy_*.mat")):
        try:
            days.append(session(path))
        except OSError as error:
            print("skipped", path.name, error)
            continue
        print(days[-1]["day"], f"fresh R2 {days[-1]['own R2']:.3f}, {days[-1]['sorted neurons']} sorted neurons", flush=True)
    pairs = [real_pair(a, b) for i, a in enumerate(days) for b in days[i + 1 :]]
    results = {"sessions": [{"day": str(d["day"]), "fresh decoder R2": d["own R2"], "sorted neurons": d["sorted neurons"],
                             "recorder pause ms": d["pause"],
                             "median spike size uV": float(np.nanmedian(d["sizes"])),
                             "crossings per channel Hz": float(d["rate"].mean()), "first half to second half": within(d)}
                            for d in days],
               "pairs": pairs, "curves": curves(pairs), "by gap": {}}
    keys = [k for k in pairs[0] if k not in ("from", "to", "months", "same recorder pause")]
    for low, high in GAPS:
        rows = [p for p in pairs if low <= p["months"] * MONTH < high and p["same recorder pause"]]
        if rows:
            results["by gap"][f"{low}-{high} days"] = {"pairs": len(rows), "months": float(np.mean([p["months"] for p in rows])),
                                                       **{k: float(np.median([p[k] for p in rows])) for k in keys}}
    print(json.dumps({k: results[k] for k in ("curves", "by gap")}, indent=1), flush=True)
    recording = electrodes.load()
    array = electrodes.fit_array(recording=recording, memory_ms=mc_rtt.MEMORY_MS)
    with ProcessPoolExecutor(WORKERS, initializer=start, initargs=(recording, array)) as pool:
        results["turnover and loudness"] = matched(pool, pairs, results["curves"]["spikes shrink per month"])
        print("best", results["turnover and loudness"]["best"], "target", results["turnover and loudness"]["target"])
        jobs = [(100 + seed, aged(m)) for m in CHECKED_MONTHS for seed in SEEDS]
        done = list(pool.map(simulated_pair, jobs))
    results["simulated implant"] = {str(m): middle(done[i * len(SEEDS) : (i + 1) * len(SEEDS)], done[0])
                                    for i, m in enumerate(CHECKED_MONTHS)}
    results["used in the simulator"] = {"spikes shrink per month": SPIKE_SHRINK, **{str(m): aged(m) for m in CHECKED_MONTHS}}
    for m, row in results["simulated implant"].items():
        print(m, "months simulated", {k: round(v, 2) for k, v in row.items()})
    Path("results/implant_aging.json").write_text(json.dumps(results, indent=1))
    print("within a day", {k: round(float(np.median([s["first half to second half"][k] for s in results["sessions"]])), 2)
                           for k in results["sessions"][0]["first half to second half"]})
    print(f"{(time.time() - began) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
