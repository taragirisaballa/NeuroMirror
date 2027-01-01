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


def average(runs):
    return {**{k: float(np.mean([r[k] for r in runs])) for k in runs[0]},
            "characters per minute by seed": [r["characters per minute"] for r in runs]}


def main():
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
    results["key size m"] = {b: float(key_grid(*BOARDS[b])[3]) for b in BOARDS}
    Path("results").mkdir(exist_ok=True)
    Path("results/typing_speed.json").write_text(json.dumps(results, indent=1))
    print(f"{(time.time() - began) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
