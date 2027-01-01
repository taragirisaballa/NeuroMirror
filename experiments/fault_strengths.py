import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from neuromirror import mc_rtt
from neuromirror.loop_faults import DT, FAULTS, Fault
from neuromirror.simulator import Calibration, Session
from neuromirror.tasks import bitrate

SEEDS = range(6)
GRID = 4
SETTLE_S, SCORED_S = 120, 300
SETUPS = {"Wiener": ("wiener", False, False), "Wiener, hardened": ("wiener", True, False),
          "Kalman": ("kalman", False, False), "Wiener, learning user": ("wiener", False, True)}
STRENGTHS = {
    "top-units": (2, 5, 10, 20, 40),
    "random-units": (0.1, 0.2, 0.3, 0.5, 0.7),
    "missed-spikes": (0.1, 0.2, 0.3, 0.5, 0.7),
    "false-spikes": (1, 2, 5, 10, 20),
    "merged-units": (5, 10, 20, 40, 60),
    "rate-drift": (0.2, 0.5, 0.8, 1.2, 1.6),
    "packet-loss": (0.05, 0.1, 0.2, 0.4, 0.6),
    "delay": (40, 100, 200, 300, 500),
    "slow-loss": (0.1, 0.2, 0.3, 0.5, 0.7),
    "tuning-drift": (15, 30, 45, 60, 90),
    "shuffled-units": (0.1, 0.2, 0.3, 0.5, 0.7),
    "noise-bursts": (3, 6, 12, 24, 48),
    "stuck-units": (0.02, 0.05, 0.1, 0.2, 0.4),
    "spike-jitter": (20, 50, 100, 200, 400),
    "outages": (0.05, 0.1, 0.2, 0.4, 0.6),
    "tired-user": (0.1, 0.2, 0.3, 0.5, 0.7),
    "distracted-user": (0.1, 0.3, 0.5, 0.8, 1.0),
    "cursor-gain": (0.4, 0.6, 0.8, 1.5, 2.5),
    "cursor-turn": (15, 30, 45, 60, 90),
}
CAUSES = ("no fault", "2 busiest units die", "2 busiest units held at their mean", "3 noise bursts a minute")
RESULTS = Path("results/fault_strengths.json")
ENCODER, CALIBRATIONS = None, {}


def start(encoder):
    global ENCODER
    ENCODER = encoder


def calibration(seed):
    if seed not in CALIBRATIONS:
        CALIBRATIONS[seed] = Calibration(ENCODER, seed, GRID)
    return CALIBRATIONS[seed]


def play(job):
    setup, key, strength, seed = job
    decoder, hardened, adapting = SETUPS[setup]
    session = Session(calibration(seed), decoder, hardened, adapting=adapting)
    if key is not None:
        session.command({"type": "fault", "id": key, "on": True, "strength": strength})
    for _ in range(int(SETTLE_S / DT)):
        session.step()
    right, wrong = session.correct, session.wrong
    moved = 0.0
    for _ in range(int(SCORED_S / DT)):
        before = session.loop.cursor
        session.step()
        moved += np.hypot(*(session.loop.cursor - before))
    right, wrong = session.correct - right, session.wrong - wrong
    return {"bits per second": bitrate(GRID**2, right, wrong, SCORED_S), "correct": right, "wrong": wrong,
            "cursor speed m/s": moved / SCORED_S}


class HeldAtMean(Fault):
    def __init__(self, units, mean):
        self.units, self.mean = units, mean

    def counts(self, step, counts, rng):
        counts = counts.astype(float)
        counts[self.units] = self.mean[self.units]
        return counts


def cause(job):
    kind, setup, seed = job
    cal = calibration(seed)
    decoder, hardened, adapting = SETUPS[setup]
    session = Session(cal, decoder, hardened, adapting=adapting)
    if kind == CAUSES[1]:
        session.command({"type": "fault", "id": "top-units", "on": True, "strength": 2})
    elif kind == CAUSES[2]:
        session.faults.add("top-units", HeldAtMean(cal.ranking()[:2], cal.log["counts"].mean(axis=0)), 0, 2)
    elif kind == CAUSES[3]:
        session.command({"type": "fault", "id": "noise-bursts", "on": True, "strength": 3})
    for _ in range(int(SETTLE_S / DT)):
        session.step()
    right, wrong = session.correct, session.wrong
    frames = [session.step() for _ in range(int(SCORED_S / DT))]
    meant, moved = np.array([f["intended"] for f in frames]), np.array([f["applied"] for f in frames])
    gain = (meant * moved).sum() / (meant**2).sum()
    return {"bits per second": bitrate(GRID**2, session.correct - right, session.wrong - wrong, SCORED_S),
            "gain": float(gain), "steady push m/s": float(np.hypot(*(moved - gain * meant).mean(axis=0))),
            "cursor speed m/s": float(np.hypot(*moved.T).mean())}


def causes(pool):
    jobs = [(kind, setup, seed) for kind in CAUSES for setup in SETUPS for seed in SEEDS]
    done = dict(zip(jobs, pool.map(cause, jobs)))
    out = {}
    for kind in CAUSES:
        for setup in SETUPS:
            runs = [done[kind, setup, seed] for seed in SEEDS]
            mean = out.setdefault(kind, {})[setup] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
            print(f"{kind:36s} {setup:22s} {mean['bits per second']:.2f} bits/s, gain {mean['gain']:.2f}, "
                  f"push {100 * mean['steady push m/s']:.1f} cm/s, cursor {100 * mean['cursor speed m/s']:.1f} cm/s")
    return out


def halfway(clean, strengths, scores):
    points = [(0.0, clean), *zip(strengths, scores)]
    for (a, high), (b, low) in zip(points, points[1:]):
        if low <= clean / 2 < high:
            return float(a + (b - a) * (high - clean / 2) / (high - low))
    return None


def main():
    if sys.argv[1:] == ["causes"]:
        with ProcessPoolExecutor(5, initializer=start, initargs=(mc_rtt.fit_encoder(),)) as pool:
            RESULTS.write_text(json.dumps({**json.loads(RESULTS.read_text()), "causes": causes(pool)}, indent=1))
        return
    began = time.time()
    jobs = [(setup, None, None, seed) for seed in SEEDS for setup in SETUPS]
    jobs += [(setup, key, strength, seed) for seed in SEEDS for key, strengths in STRENGTHS.items()
             for strength in strengths for setup in SETUPS]
    with ProcessPoolExecutor(5, initializer=start, initargs=(mc_rtt.fit_encoder(),)) as pool:
        done = dict(zip(jobs, pool.map(play, jobs, chunksize=16)))
        why = causes(pool)
    results = {"grid": f"{GRID}x{GRID}", "seeds": list(SEEDS), "settle s": SETTLE_S, "scored s": SCORED_S,
               "clean": {}, "faults": {}, "causes": why}

    def row(setup, key, strength):
        runs = [done[setup, key, strength, seed] for seed in SEEDS]
        return {**{k: float(np.mean([r[k] for r in runs])) for k in runs[0]},
                "bits per second by seed": [r["bits per second"] for r in runs]}

    for setup in SETUPS:
        results["clean"][setup] = row(setup, None, None)
    for key, strengths in STRENGTHS.items():
        entry = results["faults"][key] = {"unit": FAULTS[key].unit, "strengths": list(strengths), "setups": {}}
        print(f"\n{key} ({FAULTS[key].unit}): {strengths}")
        for setup in SETUPS:
            rows = [row(setup, key, x) for x in strengths]
            scores, clean = [r["bits per second"] for r in rows], results["clean"][setup]["bits per second"]
            half = None if key == "cursor-gain" else halfway(clean, strengths, scores)
            entry["setups"][setup] = {"rows": rows, "halved at": half}
            print(f"  {setup:22s} clean {clean:.2f} | " + "  ".join(f"{s:5.2f}" for s in scores)
                  + f" | halved at {'never' if half is None else f'{half:.3g}'}")
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=1))
    print(f"\n{len(jobs)} sessions in {(time.time() - began) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
