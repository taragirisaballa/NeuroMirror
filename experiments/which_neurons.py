import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from neuromirror.electrodes import NEURONS, make_neurons
from neuromirror.kinematics import r2
from neuromirror.loop_faults import DT, FAULTS, ImplantAge, aged
from neuromirror.simulator import Calibration, Session
from neuromirror.tasks import bitrate

SETTLE_S, SCORED_S = 120, 300
SEEDS = range(6)
SETUPS = {"Wiener": ("wiener", False, False), "Wiener, hardened": ("wiener", True, False),
          "Kalman": ("kalman", False, False), "ReFIT Kalman": ("kalman refit", False, False),
          "Wiener, learning user": ("wiener", False, True), "Kalman, learning user": ("kalman", False, True)}
TASKS = {"4x4 grid": (4, None), "8x8 grid": (8, None), "typing, QWERTY": (4, {"layout": "qwerty"}),
         "typing, OPTI-II": (4, {"layout": "opti-ii"})}
WITH_FAULTS = ("Wiener", "Wiener, hardened", "Kalman")
ARRAYS = ("crossings", "sorted")
MONTHS = (0.25, 1, 3, 6, 12)
MISTAKES = (0.1, 0.2, 0.4, 0.6)
SPEEDS = (1.0, 1.5, 2.0, 3.0)
CHECKED = ("Wiener", "Wiener, hardened", "Kalman")
CHECKED_MONTHS = (0.25, 6)
AGED_SPEEDS = (1.0, 1.5, 2.0)
EDGE = 0.002
WORKERS = 9
RESULTS = Path("results/which_neurons.json")
ENCODERS, CALIBRATIONS = {}, {}


def start(encoders):
    ENCODERS.update(encoders)


def calibration(neurons, seed, grid):
    key = neurons, seed, grid
    if key not in CALIBRATIONS:
        if len(CALIBRATIONS) > 8:
            CALIBRATIONS.clear()
        CALIBRATIONS[key] = Calibration(ENCODERS[neurons], seed, grid, neurons=neurons)
    return CALIBRATIONS[key]


def play(job):
    neurons, seed, task, setup, fault, strength = job
    grid, typing = TASKS[task]
    decoder, hardened, adapting = SETUPS[setup]
    session = Session(calibration(neurons, seed, grid), decoder, hardened, adapting=adapting, typing=typing)
    if fault:
        session.command({"type": "fault", "id": fault, "on": True, "strength": strength})
    for _ in range(int(SETTLE_S / DT)):
        session.step()
    right, wrong = session.correct, session.wrong
    deletes = session.task.deletes if typing else 0
    for _ in range(int(SCORED_S / DT)):
        session.step()
    right, wrong = session.correct - right, session.wrong - wrong
    if typing:
        return 60 * max(right + wrong - 2 * (session.task.deletes - deletes), 0) / SCORED_S
    return bitrate(grid**2, right, wrong, SCORED_S)


class AgedArray:
    def __init__(self, array, state):
        self.array, self.state = array, state

    def __getattr__(self, name):
        return getattr(self.__dict__["array"], name)

    def live(self, rng, shared=True):
        live = self.array.live(rng, shared)
        step = live.step
        live.step = lambda features, turn=None, **more: step(features, turn, **{**self.state, **more})
        return live


def implant(encoder, seed, months):
    return ImplantAge(len(encoder.channel), np.random.default_rng([50, seed]), **aged(months))


def aged_calibration(neurons, seed, months):
    key = neurons, seed, 4, months
    if key not in CALIBRATIONS:
        CALIBRATIONS[key] = Calibration(AgedArray(ENCODERS[neurons], implant(ENCODERS[neurons], seed, months).state),
                                        seed, 4, neurons=neurons)
    return CALIBRATIONS[key]


def old_decoder_offline(job):
    neurons, seed, name, months = job
    held = (aged_calibration(neurons, seed, months) if months else calibration(neurons, seed, 4)).held
    read, meant = calibration(neurons, seed, 4).model(name).predict(held["counts"]), held["intended"]
    a, b = meant - meant.mean(axis=0), read - read.mean(axis=0)
    return {"R2": float(r2(meant, read)), "gain": float((a * b).sum() / (a**2).sum()),
            "steady push m/s": float(np.hypot(*(read - meant).mean(axis=0)))}


def cause(job):
    neurons, seed, setup, speed, months, refitted = job
    decoder, hardened, adapting = SETUPS[setup]
    cal = aged_calibration(neurons, seed, months) if months and refitted else calibration(neurons, seed, 4)
    session = Session(cal, decoder, hardened, adapting=adapting)
    if months and not refitted:
        session.faults.add("implant-age", implant(ENCODERS[neurons], seed, months), 0, months)
    if speed != 1:
        session.command({"type": "fault", "id": "cursor-gain", "on": True, "strength": speed})
    for _ in range(int(SETTLE_S / DT)):
        session.step()
    right, wrong = session.correct, session.wrong
    frames = [session.step() for _ in range(int(SCORED_S / DT))]
    right, wrong = session.correct - right, session.wrong - wrong
    meant, moved = np.array([f["intended"] for f in frames]), np.array([f["applied"] for f in frames])
    gain = (meant * moved).sum() / (meant**2).sum()
    cursor = np.array([f["cursor"] for f in frames])
    low, high = session.task.bounds
    at_edge = (np.minimum(cursor - low, high - cursor) < EDGE).any(axis=1)
    return {"bits per second": bitrate(16, right, wrong, SCORED_S), "correct": right, "wrong": wrong, "gain": float(gain),
            "steady push m/s": float(np.hypot(*(moved - gain * meant).mean(axis=0))),
            "cursor speed m/s": float(np.hypot(*moved.T).mean()), "share of time at the edge": float(at_edge.mean())}


def causes(pool):
    jobs = [(n, seed, setup, speed, 0, False) for n in NEURONS for seed in SEEDS for setup in CHECKED for speed in SPEEDS]
    jobs += [(n, seed, setup, speed, m, refitted) for n in ARRAYS for seed in SEEDS for m in CHECKED_MONTHS
             for setup in CHECKED for speed in AGED_SPEEDS for refitted in (False, True)]
    done = dict(zip(jobs, pool.map(cause, jobs, chunksize=12)))
    out = {}
    for n, _, setup, speed, m, refitted in [j for j in jobs if j[1] == 0]:
        runs = [done[n, seed, setup, speed, m, refitted] for seed in SEEDS]
        age = f"{m} months, {'new' if refitted else 'old'} decoder" if m else "today"
        mean = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        out.setdefault(n, {}).setdefault(age, {}).setdefault(setup, {})[str(speed)] = {
            **mean, "bits per second by seed": [r["bits per second"] for r in runs]}
        print(f"{n:14s} {age:24s} {setup:17s} x{speed} {mean['bits per second']:.2f} bits/s, {mean['correct']:.0f} right "
              f"{mean['wrong']:.0f} wrong, gain {mean['gain']:.2f}, push {100 * mean['steady push m/s']:.1f} cm/s, "
              f"cursor {100 * mean['cursor speed m/s']:.1f} cm/s, "
              f"{mean['share of time at the edge']:.0%} at the edge", flush=True)
    checks = [(n, seed, name, m) for n in ARRAYS for seed in SEEDS for name in ("wiener", "kalman") for m in (0, *CHECKED_MONTHS)]
    done = dict(zip(checks, pool.map(old_decoder_offline, checks, chunksize=6)))
    still = {}
    for n, _, name, m in [c for c in checks if c[1] == 0]:
        runs = [done[n, seed, name, m] for seed in SEEDS]
        still.setdefault(n, {}).setdefault(name, {})[str(m)] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        print("the first decoder, offline:", n, name, m, "months", still[n][name][str(m)], flush=True)
    return {"in the loop": out, "the first decoder, offline": still}


def offline(job):
    neurons, seed, setup = job
    decoder, hardened, _ = SETUPS[setup]
    return calibration(neurons, seed, 4).offline_r2(decoder, hardened)


def ranks(x):
    return np.argsort(np.argsort(x))


def main():
    began = time.time()
    encoders = {name: make_neurons(name) for name in NEURONS}
    if sys.argv[1:] == ["causes"]:
        with ProcessPoolExecutor(WORKERS, initializer=start, initargs=(encoders,)) as pool:
            RESULTS.write_text(json.dumps({**json.loads(RESULTS.read_text()), "cursor speed and recalibration": causes(pool)},
                                          indent=1))
        print(f"{(time.time() - began) / 60:.1f} min")
        return
    jobs = [(n, seed, task, setup, None, None) for n in NEURONS for seed in SEEDS for task in TASKS for setup in SETUPS]
    jobs += [(n, seed, "4x4 grid", setup, key, spec.default) for n in NEURONS for seed in SEEDS for setup in WITH_FAULTS
             for key, spec in FAULTS.items() if not spec.needs_array]
    jobs += [(n, seed, "4x4 grid", setup, "implant-age", m) for n in ARRAYS for seed in SEEDS for setup in SETUPS
             for m in MONTHS]
    jobs += [("sorted", seed, "4x4 grid", setup, "sorting-mistakes", x) for seed in SEEDS for setup in WITH_FAULTS
             for x in MISTAKES]
    jobs.sort(key=lambda j: (j[0], j[1], TASKS[j[2]][0]))
    checks = [(n, seed, setup) for n in NEURONS for seed in SEEDS for setup in list(SETUPS)[:4]]
    with ProcessPoolExecutor(WORKERS, initializer=start, initargs=(encoders,)) as pool:
        done = dict(zip(jobs, pool.map(play, jobs, chunksize=8)))
        scores = dict(zip(checks, pool.map(offline, checks, chunksize=4)))
    score = lambda *job: [done[(job[0], seed, *job[1:])] for seed in SEEDS]
    row = lambda runs: {"mean": float(np.mean(runs)), "by seed": runs}
    results = {"settle s": SETTLE_S, "scored s": SCORED_S, "seeds": list(SEEDS), "sessions": len(jobs)}
    results["no fault"] = {n: {task: {s: row(score(n, task, s, None, None)) for s in SETUPS} for task in TASKS} for n in NEURONS}
    results["offline R2"] = {n: {s: row([scores[n, seed, s] for seed in SEEDS]) for s in list(SETUPS)[:4]} for n in NEURONS}
    results["faults at their defaults"] = {n: {s: {key: row(score(n, "4x4 grid", s, key, spec.default))
                                                   for key, spec in FAULTS.items() if not spec.needs_array}
                                               for s in WITH_FAULTS} for n in NEURONS}
    results["implant age, months"] = {n: {s: {str(m): row(score(n, "4x4 grid", s, "implant-age", m)) for m in MONTHS}
                                          for s in SETUPS} for n in ARRAYS}
    results["sorting mistakes"] = {s: {str(x): row(score("sorted", "4x4 grid", s, "sorting-mistakes", x)) for x in MISTAKES}
                                   for s in WITH_FAULTS}
    table = {n: np.array([results["no fault"][n][t][s]["mean"] / (1 if t[0].isdigit() else 10) for t in TASKS for s in SETUPS]
                         + [results["faults at their defaults"][n][s][k]["mean"] for s in WITH_FAULTS
                            for k in results["faults at their defaults"][n][s]]) for n in NEURONS}
    results["rank correlation with mc-rtt over every condition"] = {
        n: float(np.corrcoef(ranks(table[n]), ranks(table["mc-rtt"]))[0, 1]) for n in NEURONS}
    RESULTS.write_text(json.dumps(results, indent=1))
    for task in TASKS:
        print(task)
        for n in NEURONS:
            print(f"  {n:14s} " + "  ".join(f"{s} {results['no fault'][n][task][s]['mean']:.2f}" for s in SETUPS))
    print("offline R2")
    for n in NEURONS:
        print(f"  {n:14s} " + "  ".join(f"{s} {v['mean']:.2f}" for s, v in results["offline R2"][n].items()))
    for s in WITH_FAULTS:
        print(f"faults, {s}: " + " | ".join(NEURONS))
        for key in results["faults at their defaults"]["mc-rtt"][s]:
            print(f"  {key:16s} " + "  ".join(f"{results['faults at their defaults'][n][s][key]['mean']:5.2f}" for n in NEURONS))
    for n in ARRAYS:
        for s in SETUPS:
            print(f"age, {n}, {s}: {results['no fault'][n]['4x4 grid'][s]['mean']:.2f} -> "
                  + "  ".join(f"{m} mo {v['mean']:.2f}" for m, v in results["implant age, months"][n][s].items()))
    for s, v in results["sorting mistakes"].items():
        print(f"sorting mistakes, {s}: " + "  ".join(f"{x}: {r['mean']:.2f}" for x, r in v.items()))
    print(results["rank correlation with mc-rtt over every condition"])
    print(f"{len(jobs)} sessions in {(time.time() - began) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
