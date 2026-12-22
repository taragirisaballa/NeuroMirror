import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from encoding_model import FEATURE_SETS, design, fit_model, load, runs  # noqa: E402

from neuromirror.closed_loop import ClosedLoop  # noqa: E402
from neuromirror.kinematics import KalmanFilter, WienerFilter, r2  # noqa: E402
from neuromirror.tasks import GridTask, random_sequence  # noqa: E402
from neuromirror.user import SimulatedUser  # noqa: E402

DT = 0.02
LAG_BINS = 8
FACTORS = 8
CALIBRATION_S = 300
HELD_OUT_S = 120
SESSION_S = 300
SEEDS = (0, 1, 2)
START = (0.0, 0.06)


def encoder_model():
    counts, velocity, position, split = load()
    features, valid = design(velocity, position, FEATURE_SETS["velocity + speed + position"], LAG_BINS)
    return fit_model(counts, features, runs(split, valid, "train"), FACTORS)


MAX_SPEED = 0.44


def user_params():
    return {**json.loads(Path("results/simulated_user.json").read_text())["parameters"], "max_speed": MAX_SPEED}


GRIDS = (8, 6, 4)
VARIANTS = {
    "Wiener, 20 ms history": lambda: WienerFilter(history=1, alpha=10.0),
    "Wiener, 60 ms history": lambda: WienerFilter(history=3, alpha=10.0),
    "Wiener, 100 ms history": lambda: WienerFilter(history=5, alpha=10.0),
    "Wiener, 200 ms history": lambda: WienerFilter(history=10, alpha=10.0),
    "Wiener, 400 ms history": lambda: WienerFilter(history=20, alpha=10.0),
    "Wiener, 200 ms, heavy ridge": lambda: WienerFilter(history=10, alpha=3000.0),
    "Kalman filter": lambda: KalmanFilter(),
}
DELAYS = (0.06, 0.12, 0.18, 0.24)


def sequence(seed, n, count=3000):
    rng = np.random.default_rng(seed)
    return [int(i) for i in random_sequence(np.arange(n * n)[:, None], count, rng)[:, 0]]


def session(encoder, seed, seconds, n, decoder=None, **user):
    rng = np.random.default_rng(seed)
    loop = ClosedLoop(SimulatedUser(dt=DT, rng=rng, **{**user_params(), **user}), encoder.live(rng),
                      GridTask(sequence(seed, n), n=n, spacing=0.12 / n, dt=DT), START, decoder=decoder)
    log = loop.run(int(seconds / DT))
    return loop.task, log


def summary(task):
    s = task.score()
    picked = [t for t in task.trials if t["selected"] is not None]
    s["seconds per selection"] = float(np.mean([t["steps"] * DT for t in picked])) if picked else None
    return s


def closed(encoder, seed, n, model, **user):
    task, log = session(encoder, 300 + seed, SESSION_S, n, decoder=model.live(), **user)
    return {**summary(task), "closed-loop R2": float(r2(log["intended"], log["decoded"]))}


def mean(rows, keys=("offline R2", "bits per second", "correct", "wrong", "timed out", "closed-loop R2")):
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys if k in rows[0]}
    out["bits per second by seed"] = [float(r["bits per second"]) for r in rows]
    return out


def calibrated(encoder, seed, n):
    _, cal = session(encoder, 100 + seed, CALIBRATION_S, n)
    _, held = session(encoder, 200 + seed, HELD_OUT_S, n)
    return cal, held


def fit(make, cal, held):
    model = make().fit([cal["counts"]], [cal["intended"]])
    return model, float(r2(held["intended"], model.predict(held["counts"])))


def main():
    encoder = encoder_model()
    results = {"calibration s": CALIBRATION_S, "session s": SESSION_S, "seeds": list(SEEDS),
               "user": user_params(), "workspace m": 0.12, "hold s": 0.45}

    grids = {}
    for n in GRIDS:
        rows = {}
        for seed in SEEDS:
            cal, held = calibrated(encoder, seed, n)
            hand, _ = session(encoder, 300 + seed, SESSION_S, n)
            rows.setdefault("hand control", []).append(summary(hand))
            for name in ("Wiener, 200 ms history", "Kalman filter"):
                model, offline = fit(VARIANTS[name], cal, held)
                rows.setdefault(name, []).append({"offline R2": offline, **closed(encoder, seed, n, model)})
        grids[f"{n}x{n}"] = {name: mean(r) for name, r in rows.items()}
        print(f"{n}x{n}", {k: round(v["bits per second"], 2) for k, v in grids[f"{n}x{n}"].items()}, flush=True)
    results["grids"] = grids

    n = 4
    variants = {}
    for seed in SEEDS:
        cal, held = calibrated(encoder, seed, n)
        for name, make in VARIANTS.items():
            model, offline = fit(make, cal, held)
            variants.setdefault(name, []).append({"offline R2": offline, **closed(encoder, seed, n, model)})
    variants = {name: mean(r) for name, r in variants.items()}
    for name, v in variants.items():
        print(f"{name:30s} offline {v['offline R2']:.3f}  closed-loop R2 {v['closed-loop R2']:.3f}  "
              f"bits/s {v['bits per second']:.2f}  by seed {[round(x, 2) for x in v['bits per second by seed']]}", flush=True)
    names = list(variants)
    offline = np.array([variants[k]["offline R2"] for k in names])
    bits = np.array([variants[k]["bits per second"] for k in names])
    rank = lambda x: np.argsort(np.argsort(x))
    results["offline vs closed loop, 4x4"] = {
        "decoders": variants,
        "rank correlation, offline R2 vs bits per second": float(np.corrcoef(rank(offline), rank(bits))[0, 1]),
        "best offline": names[int(np.argmax(offline))], "best closed loop": names[int(np.argmax(bits))]}
    print("rank correlation", round(results["offline vs closed loop, 4x4"]["rank correlation, offline R2 vs bits per second"], 3),
          "| best offline:", names[int(np.argmax(offline))], "| best closed loop:", names[int(np.argmax(bits))], flush=True)

    delays = {}
    for delay in DELAYS:
        rows = []
        for seed in SEEDS:
            cal, held = calibrated(encoder, seed, n)
            model, offline = fit(VARIANTS["Wiener, 200 ms history"], cal, held)
            rows.append({"offline R2": offline, **closed(encoder, seed, n, model, delay=delay)})
        delays[f"{delay * 1000:.0f} ms"] = mean(rows)
        print("visual delay", delay, [round(x, 2) for x in delays[f"{delay * 1000:.0f} ms"]["bits per second by seed"]], flush=True)
    results["visual delay, Wiener 200 ms, 4x4"] = delays

    Path("results").mkdir(exist_ok=True)
    Path("results/closed_loop.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
