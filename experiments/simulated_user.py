import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from neuromirror.session import open_session
from neuromirror.tasks import TargetTask, hand_control, reach_metrics, target_changes
from neuromirror.user import SimulatedUser

PATH = Path("data/raw/dandi/000129/sub-Indy_desc-train_behavior+ecephys.nwb")
DT = 0.02
SEEDS = (0, 1, 2)
START = {"stiffness": 60.0, "damping": 15.0, "reaction": 0.22, "reaction_sd": 0.05, "aim": 0.2, "aim_tau": 0.2,
         "noise": 0.2, "tremor": 0.3}


def load(path=PATH):
    step = int(round(DT * 1000))
    with open_session(path) as session:
        cursor = session.signals["cursor_pos"].read()[::step]
        velocity = session.signals["finger_vel"].read()[::step]
        target = session.signals["target_pos"].read()[::step]
    return cursor, velocity, target


def summary(m):
    slope = np.polyfit(m["distance"], m["peak speed"], 1)[0]
    q = lambda k, p: float(np.nanpercentile(m[k], p))
    return {"onset median": q("onset", 50), "onset p10": q("onset", 10), "onset p90": q("onset", 90),
            "acquire median": q("acquire", 50), "acquire p10": q("acquire", 10), "acquire p90": q("acquire", 90),
            "peak speed median": q("peak speed", 50), "peak speed per metre": float(slope),
            "path efficiency median": q("path efficiency", 50), "path efficiency p10": q("path efficiency", 10),
            "hold path median": q("hold path", 50), "initial error median": q("initial error", 50),
            "initial error p90": q("initial error", 90), "interval median": q("interval", 50)}


FITTED = ("onset median", "onset p10", "onset p90", "acquire median", "acquire p10", "acquire p90",
          "peak speed median", "peak speed per metre", "path efficiency median", "path efficiency p10",
          "hold path median", "initial error median", "initial error p90")


def simulate(params, sequence, start, seed):
    user = SimulatedUser(dt=DT, rng=np.random.default_rng(seed), **params)
    task = TargetTask(sequence, dt=DT)
    log = hand_control(user, task, start, max_steps=len(sequence) * 400)
    return reach_metrics(log["cursor"], log["velocity"], log["target"], DT), len(task.acquired)


def pooled(results):
    return {k: np.concatenate([r[k] for r in results]) for k in results[0]}


def simulated_summary(params, sequence, start):
    runs = [simulate(params, sequence, start, s) for s in SEEDS]
    return summary(pooled([m for m, _ in runs])), sum(a for _, a in runs) / (len(SEEDS) * len(sequence))


def to_params(x):
    return {k: float(np.exp(v)) for k, v in zip(START, x)}


def main():
    cursor, velocity, target = load()
    starts = target_changes(target)
    half = len(starts) // 2
    parts = {"fit": (starts[0], starts[half]), "test": (starts[half], starts[-1] + 1)}
    real, sequences = {}, {}
    for name, (a, b) in parts.items():
        real[name] = summary(reach_metrics(cursor[a:b], velocity[a:b], target[a:b], DT))
        changes = target_changes(target[a:b]) + a
        sequences[name] = (target[changes], cursor[changes[0]])
    print("real fit half", {k: round(v, 3) for k, v in real["fit"].items()}, flush=True)

    def loss(x):
        sim, acquired = simulated_summary(to_params(x), *sequences["fit"])
        return sum(((sim[k] - real["fit"][k]) / real["fit"][k]) ** 2 for k in FITTED) + (1 - acquired) ** 2

    best = minimize(loss, np.log(list(START.values())), method="Nelder-Mead",
                    options={"xatol": 1e-3, "fatol": 1e-5, "maxiter": 1200})
    params = to_params(best.x)
    print("fitted", {k: round(v, 4) for k, v in params.items()}, "loss", round(best.fun, 4), flush=True)

    results = {"bin s": DT, "reaches": {k: int(np.ptp(np.searchsorted(starts, v))) for k, v in parts.items()},
               "parameters": params, "visual delay s (fixed)": 0.12, "fit loss": float(best.fun),
               "fitted on": list(FITTED)}
    for name in parts:
        sim, acquired = simulated_summary(params, *sequences[name])
        results[name] = {"real": real[name], "simulated": sim, "targets acquired": acquired}
        print(name, "acquired", round(acquired, 3))
        for k in real[name]:
            print(f"  {k:24s} real {real[name][k]:8.3f}  sim {sim[k]:8.3f}")
    Path("results").mkdir(exist_ok=True)
    Path("results/simulated_user.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
