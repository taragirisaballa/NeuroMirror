import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from neuromirror import mc_rtt
from neuromirror.keyboard import TypingTask, key_grid, phrase_order
from neuromirror.loop_faults import DT
from neuromirror.simulator import START, Calibration, Session, user_params

SESSION_S = 300
CHOOSING_SEEDS, SEEDS = range(100, 106), range(8)
HOLDS, REPEATS = (0.2, 0.3, 0.44, 0.6, 0.8, 1.0), ("same", 0.7, 1.0, 1.5)
SETUPS = {"by hand": (None, False, False), "Wiener": ("wiener", False, False), "Wiener, hardened": ("wiener", True, False),
          "Kalman": ("kalman", False, False), "ReFIT Kalman": ("kalman refit", False, False),
          "Wiener, learning user": ("wiener", False, True), "Kalman, learning user": ("kalman", False, True)}
CHOOSING = ("Wiener", "Kalman", "Wiener, learning user")
BOARDS = {"QWERTY": ("qwerty", None), "ABCDEF": ("abcdef", None), "OPTI-II": ("opti-ii", None),
          "OPTI-II, QWERTY-size keys": ("opti-ii", 0.012)}
GAINS = (0.6, 0.8, 1.0, 1.25, 1.5)
RESULTS = Path("results/typing_speed.json")
ENCODER, CALIBRATIONS = None, {}


def start(encoder):
    global ENCODER
    ENCODER = encoder


def calibration(seed, quick):
    key = seed, quick
    if key not in CALIBRATIONS:
        params = user_params()
        if quick:
            params["reaction"] = params["reaction"] / 2
        CALIBRATIONS[key] = Calibration(ENCODER, seed, 4, params)
    return CALIBRATIONS[key]


def play(job):
    setup, board, hold, repeat, seed, quick = job
    decoder, hardened, adapting = SETUPS[setup]
    layout, size = BOARDS[board]
    session = Session(calibration(seed, quick), decoder or "wiener", hardened, adapting=adapting, typing={"layout": layout})
    task = TypingTask(phrase_order(300 + seed), layout, hold, hold if repeat == "same" else repeat, size, dt=DT, start=START)
    session.task = session.loop.task = task
    if decoder is None:
        session.loop.decoder = None
    moved = 0.0
    for _ in range(int(SESSION_S / DT)):
        before = session.loop.cursor
        session.step()
        moved += np.hypot(*(session.loop.cursor - before))
    doubled = sum(b["selected"] == a["selected"] and b["selected"] != b["target"]
                  for a, b in zip(task.trials, task.trials[1:]))
    return {**task.score(), "accidental doubles": doubled, "cursor speed m/s": moved / SESSION_S}


def visits(job):
    setup, board, gain, seed = job
    decoder, hardened, adapting = SETUPS[setup]
    session = Session(calibration(seed, False), decoder, hardened, adapting=adapting, typing={"layout": BOARDS[board][0]})
    if gain != 1:
        session.command({"type": "fault", "id": "cursor-gain", "on": True, "strength": gain})
    task, entered, on_target, moved, before = session.task, 0, 0, 0.0, None
    steps = int(SESSION_S / DT)
    for _ in range(steps):
        target, cursor = task.target_index, session.loop.cursor
        session.step()
        moved += np.hypot(*(session.loop.cursor - cursor))
        here = task.locate(session.loop.cursor)
        entered += here == target and before != (target, target)
        on_target += here == target
        before = target, here
    score = task.score()
    return {"characters per minute": score["characters per minute"], "wrong": score["wrong"],
            "selections": score["selections"], "visits to the wanted key per press": entered / max(score["selections"], 1),
            "share of time on the wanted key": on_target / steps, "cursor speed m/s": moved / SESSION_S}


def speeds(pool):
    setups, boards = ("Wiener", "Wiener, learning user"), ("QWERTY", "OPTI-II")
    jobs = [(s, b, g, seed) for s in setups for b in boards for g in GAINS for seed in SEEDS]
    done = dict(zip(jobs, pool.map(visits, jobs)))
    out = {}
    for s in setups:
        for b in boards:
            for g in GAINS:
                runs = [done[s, b, g, seed] for seed in SEEDS]
                mean = out.setdefault(f"{s}, {b}", {})[str(g)] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
                print(f"{s:22s} {b:8s} cursor {g:4}x  {mean['characters per minute']:5.1f} a minute, "
                      f"{mean['wrong']:.0f} wrong of {mean['selections']:.0f}, "
                      f"{mean['visits to the wanted key per press']:.1f} visits a press, "
                      f"{100 * mean['share of time on the wanted key']:.0f}% of the time on it, "
                      f"{100 * mean['cursor speed m/s']:.1f} cm/s", flush=True)
    return out


def average(runs):
    return {**{k: float(np.mean([r[k] for r in runs])) for k in runs[0]},
            "characters per minute by seed": [r["characters per minute"] for r in runs]}


def main():
    if sys.argv[1:] == ["speeds"]:
        with ProcessPoolExecutor(5, initializer=start, initargs=(mc_rtt.fit_encoder(),)) as pool:
            RESULTS.write_text(json.dumps({**json.loads(RESULTS.read_text()), "cursor speed": speeds(pool)}, indent=1))
        return
    began = time.time()
    results = {"session s": SESSION_S, "choosing seeds": list(CHOOSING_SEEDS), "seeds": list(SEEDS)}
    with ProcessPoolExecutor(5, initializer=start, initargs=(mc_rtt.fit_encoder(),)) as pool:
        def run(jobs):
            return dict(zip(jobs, pool.map(play, jobs, chunksize=4)))

        boards = ("QWERTY", "OPTI-II")
        jobs = [(s, b, h, r, seed, False) for seed in CHOOSING_SEEDS for s in CHOOSING for b in boards
                for h in HOLDS for r in REPEATS if r == "same" or r > h]
        done = run(jobs)
        results["choosing"] = {}
        for h in HOLDS:
            for r in REPEATS:
                if r != "same" and r <= h:
                    continue
                cells = {f"{s}, {b}": average([done[s, b, h, r, seed, False] for seed in CHOOSING_SEEDS])
                         for s in CHOOSING for b in boards}
                mean = float(np.mean([c["characters per minute"] for c in cells.values()]))
                results["choosing"][f"hold {h}, repeat {r}"] = {"hold": h, "repeat": r, "mean": mean, "cells": cells}
                print(f"hold {h:4} repeat {r!s:5} mean {mean:5.1f} | "
                      + "  ".join(f"{c['characters per minute']:5.1f}" for c in cells.values()), flush=True)
        best = max(results["choosing"].values(), key=lambda c: c["mean"])
        hold, repeat = best["hold"], best["repeat"]
        results["chosen"] = {"hold": hold, "repeat": repeat}
        print("chosen", hold, repeat, flush=True)

        jobs = [(s, b, hold, repeat, seed, quick) for seed in SEEDS for s in SETUPS for b in BOARDS for quick in (False, True)]
        done = run(jobs)
        for name, quick in (("typing", False), ("typing, half the reaction time", True)):
            print(name)
            results[name] = {}
            for s in SETUPS:
                results[name][s] = {b: average([done[s, b, hold, repeat, seed, quick] for seed in SEEDS]) for b in BOARDS}
                print(f"  {s:22s} " + "  ".join(
                    f"{b}: {c['characters per minute']:5.1f} ({c['wrong']:.0f} wrong of {c['selections']:.0f}, "
                    f"{100 * c['cursor speed m/s']:.1f} cm/s)" for b, c in results[name][s].items()), flush=True)
        results["cursor speed"] = speeds(pool)
    results["key size m"] = {b: float(key_grid(*BOARDS[b])[3]) for b in BOARDS}
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=1))
    print(f"{(time.time() - began) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
