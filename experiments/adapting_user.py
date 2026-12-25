import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import closed_loop  # noqa: E402
import loop_faults  # noqa: E402
import refit  # noqa: E402
from closed_loop import (DT, SEEDS, SESSION_S, START, VARIANTS, calibrated, encoder_model, fit,  # noqa: E402
                         sequence, session, user_params)

from neuromirror import mc_rtt  # noqa: E402
from neuromirror.closed_loop import NAMES, ClosedLoop  # noqa: E402
from neuromirror.encoding import kinematic_features  # noqa: E402
from neuromirror.simulator import ADAPT_S, Calibration, Session  # noqa: E402
from neuromirror.tasks import GridTask, bitrate, grid_sequence  # noqa: E402
from neuromirror.user import SimulatedUser  # noqa: E402

WINDOWS = (5.0, 15.0, 45.0)
SENSITIVITY = (("Wiener, 200 ms history", 4), ("Kalman filter", 4), ("Wiener, 200 ms, heavy ridge", 4),
               ("Wiener, 200 ms history", 8))
LEARNED = ("Wiener, 200 ms history", "Kalman filter", "Wiener, 200 ms, heavy ridge", "Wiener, 20 ms history")
KILL_S, RECOVERY_S, BIN_S = 150, 300, 30


def efforts():
    _, velocity, _, _ = mc_rtt.load()
    speed = np.hypot(*velocity[np.isfinite(velocity).all(axis=1)].T)
    return {"95th percentile": float(np.percentile(speed, 95)), "99th percentile": float(np.percentile(speed, 99)),
            "99.9th percentile": float(user_params()["max_speed"])}


def known(gain, bias=(0.0, 0.0), delay=0, smooth=0.0, adapt=ADAPT_S, seconds=120.0, seed=0):
    user = SimulatedUser(dt=DT, rng=np.random.default_rng(seed), adapt=adapt, **user_params())
    task = GridTask(grid_sequence(seed, 4, 3000), n=4, spacing=0.03, dt=DT)
    cursor, past, out = np.array(START), [], np.zeros(2)
    a = np.exp(-DT / smooth) if smooth else 0.0
    for _ in range(int(seconds / DT)):
        u = user.step(cursor, task.target, bounds=task.bounds)
        past.append(np.asarray(gain) @ u + np.asarray(bias))
        out = a * out + (1 - a) * (past[-1 - delay] if len(past) > delay else np.zeros(2))
        cursor = np.clip(cursor + DT * out, *task.bounds)
        task.step(cursor)
    return task.score()["bits per second"], user


def known_decoders():
    turn = np.array([[np.cos(0.6), -np.sin(0.6)], [np.sin(0.6), np.cos(0.6)]])
    cases = {"perfect": {"gain": np.eye(2)},
             "weak and lopsided": {"gain": [[0.21, 0.03], [0.05, 0.39]]},
             "weak, biased, 100 ms late": {"gain": [[0.21, 0.03], [0.05, 0.39]], "bias": (0.01, -0.005), "delay": 5},
             "rotated 34 degrees, 100 ms late": {"gain": turn, "delay": 5},
             "perfect, smoothed over 100 ms": {"gain": np.eye(2), "smooth": 0.1},
             "perfect, smoothed over 300 ms": {"gain": np.eye(2), "smooth": 0.3},
             "dead": {"gain": np.zeros((2, 2))},
             "mirrored left-right": {"gain": np.diag([-1.0, 1.0])}}
    out = {}
    for name, case in cases.items():
        plain, _ = known(adapt=0.0, **case)
        adapting, user = known(**case)
        out[name] = {"true gain": np.asarray(case["gain"], dtype=float).tolist(),
                     "true bias": list(case.get("bias", (0.0, 0.0))),
                     "true delay s": case.get("delay", 0) * DT, "smoothing s": case.get("smooth", 0.0),
                     "learned": user.belief(), "bits per second, plain": plain, "bits per second, adapting": adapting}
        print(name, round(plain, 2), "->", round(adapting, 2), "| learned gain", np.round(user.gain, 2).tolist(),
              "bias", np.round(user.bias, 4).tolist(), "lag", user.lag * DT, flush=True)
    return out


def step_response(encoder, model, speed=0.1, move=30, rest=30, repeats=12, seed=5):
    rng = np.random.default_rng(seed)
    intents, onsets = [], []
    for _ in range(repeats):
        for theta in rng.permutation(8) * np.pi / 4:
            d = np.array([np.cos(theta), np.sin(theta)])
            for sign in (1, -1):
                onsets.append((len(intents), sign * d))
                intents += [sign * speed * d] * move + [np.zeros(2)] * rest
    u = np.array(intents)
    position = np.array(START) + np.cumsum(u, axis=0) * DT
    live = encoder.live(np.random.default_rng(seed + 1))
    counts = np.array([live.step(kinematic_features(u[t][None], position[t][None], NAMES)[0]) for t in range(len(u))])
    v = model.predict(counts)
    axis = lambda k: float(np.mean([v[s:s + move][:, k].mean() / (speed * d[k]) for s, d in onsets if abs(d[k]) > 0.99]))
    return {"x": axis(0), "y": axis(1)}


def loop_session(encoder, seed, n, decoder, **user):
    rng = np.random.default_rng(seed)
    loop = ClosedLoop(SimulatedUser(dt=DT, rng=rng, **{**user_params(), **user}), encoder.live(rng),
                      GridTask(sequence(seed, n), n=n, spacing=0.12 / n, dt=DT), START, decoder=decoder)
    log = loop.run(int(SESSION_S / DT))
    return loop.task, log, loop.user


def learned(encoder, effort_cap):
    out = {}
    for name in LEARNED:
        rows = []
        for seed in SEEDS:
            cal, held = calibrated(encoder, seed, 4)
            model, _ = fit(VARIANTS[name], cal, held)
            task, log, user = loop_session(encoder, 300 + seed, 4, model.live(), adapt=ADAPT_S)
            if seed == 0:
                check, _ = session(encoder, 300, SESSION_S, 4, decoder=model.live(), adapt=ADAPT_S)
                assert check.score() == task.score()
            rows.append({"belief": user.belief(),
                         "open-loop step response": {"at 0.1 m/s": step_response(encoder, model),
                                                     "at the effort cap": step_response(encoder, model, effort_cap)},
                         "bits per second": task.score()["bits per second"],
                         "time at the effort cap": float(np.mean(np.hypot(*log["intended"].T) >= effort_cap - 1e-9))})
        out[name] = rows
        print(name, [(np.round(np.diag(r["belief"]["gain"]), 2).tolist(), r["belief"]["lag_s"],
                      {at: {k: round(x, 2) for k, x in v.items()} for at, v in r["open-loop step response"].items()},
                      round(r["time at the effort cap"], 2)) for r in rows], flush=True)
    return out


def sensitivity(encoder, caps):
    cache, out = {}, {}
    settings = [("plain", 0.0, None)] + [(f"window {w:.0f} s, effort {label}", w, cap)
                                         for w in WINDOWS for label, cap in caps.items()]
    for name, n in SENSITIVITY:
        row = {}
        for label, window, cap in settings:
            bits = []
            for seed in SEEDS:
                if (seed, n) not in cache:
                    cache[seed, n] = calibrated(encoder, seed, n)
                cal, held = cache[seed, n]
                model, _ = fit(VARIANTS[name], cal, held)
                task, _ = session(encoder, 300 + seed, SESSION_S, n, decoder=model.live(), adapt=window, effort=cap)
                bits.append(task.score()["bits per second"])
            row[label] = {"bits per second": float(np.mean(bits)), "bits per second by seed": bits}
        out[f"{name}, {n}x{n}"] = row
        print(f"{name}, {n}x{n}", {k: round(v["bits per second"], 2) for k, v in row.items()}, flush=True)
    return out


def windows(frames, n_targets):
    marks = [{"correct": 0, "wrong": 0}] + [f["score"] for f in frames if f["step"] % int(BIN_S / DT) == 0]
    return [bitrate(n_targets, b["correct"] - a["correct"], b["wrong"] - a["wrong"], BIN_S)
            for a, b in zip(marks[:-1], marks[1:])]


def recovery(encoder):
    out, cals = {}, {seed: Calibration(encoder, seed=seed, grid=4) for seed in SEEDS}
    for hardened, adapting, kill in itertools.product((False, True), (False, True), (True, False)):
        runs = []
        for seed in SEEDS:
            s = Session(cals[seed], "wiener", hardened, adapting=adapting)
            frames = []
            for step in range(int(RECOVERY_S / DT)):
                if kill and step == int(KILL_S / DT):
                    s.command({"type": "fault", "id": "top-units", "on": True})
                frames.append(s.step())
            beliefs = [[round(g, 3) for g in np.diag(f["belief"]["gain"])] if f["belief"] else None
                       for f in frames if f["step"] % int(10 / DT) == 0]
            runs.append({"bits per second, every 30 s": windows(frames, len(s.task.targets)),
                         "gain diagonal every 10 s": beliefs})
        label = (f"{'hardened' if hardened else 'plain'} Wiener, {'adapting' if adapting else 'plain'} user"
                 + ("" if kill else ", no fault"))
        out[label] = runs
        average = np.mean([r["bits per second, every 30 s"] for r in runs], axis=0)
        print(label, np.round(average, 2).tolist(), flush=True)
    return out


def main():
    t0 = time.perf_counter()
    encoder = encoder_model()
    caps = efforts()
    results = {"adaptation window s": ADAPT_S, "effort caps m/s": caps, "seeds": list(SEEDS),
               "session s": SESSION_S}
    results["known decoders"] = known_decoders()
    results["what it learns from the real decoders, 4x4"] = learned(encoder, caps["99.9th percentile"])
    results["closed loop (step 23)"] = closed_loop.run(encoder, adapt=ADAPT_S)
    print(f"step 23 done ({time.perf_counter() - t0:.0f} s)", flush=True)
    results["ReFIT (step 24)"] = refit.run(encoder, adapt=ADAPT_S)
    print(f"step 24 done ({time.perf_counter() - t0:.0f} s)", flush=True)
    results["faults (step 25)"] = loop_faults.run(encoder, adapt=ADAPT_S)
    print(f"step 25 done ({time.perf_counter() - t0:.0f} s)", flush=True)
    results["window and effort"] = sensitivity(encoder, caps)
    results[f"top 10 units die at {KILL_S} s"] = recovery(encoder)
    results["seconds"] = time.perf_counter() - t0
    Path("results").mkdir(exist_ok=True)
    Path("results/adapting_user.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
