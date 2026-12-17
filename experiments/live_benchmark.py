import json
import sys
from pathlib import Path

import mne
import numpy as np

from neuromirror.benchmark import CHEATS, make_folds, run_benchmark
from neuromirror.datasets import PhysionetImagery
from neuromirror.decoders import BandPowerDecoder, RecenteredDecoder
from neuromirror.benchmark import _prepare
from neuromirror.report import render

DECODERS = {"band power": BandPowerDecoder(), "re-centered": RecenteredDecoder(),
            "re-centered, repair": RecenteredDecoder(repair=True)}
STEP_13_NETWORK = {f"loss {n}": f"{n}, fill" for n in
                   ("1%, 50 ms bursts", "5%, 50 ms bursts", "10%, 50 ms bursts", "1%, 500 ms bursts",
                    "5%, 500 ms bursts")}
STEP_13_EYE = {name: f"{name}, 0.5-3.5 s".replace("one class", "T1") for name in CHEATS}


def old(name):
    return json.loads(Path(f"results/{name}.json").read_text())


def same(a, b, tolerance=1e-12):
    return bool(np.allclose([a["mean"], *a["ci95"]], [b["mean"], *b["ci95"]], rtol=0, atol=tolerance))


def reproduction(results, task):
    checks = {}
    recentered, repair = results["re-centered"], results["re-centered, repair"]
    step_12 = old("live_riemannian")["offline accuracy"]
    checks["re-centered offline accuracy == step 12, every subject"] = all(
        recentered["offline accuracy"][s] == step_12[str(s)] for s in recentered["offline accuracy"])
    stress = old("riemann_stress")
    checks["re-centered clean == step 13"] = same(recentered["clean"], stress["clean"])
    for name, entry in recentered["conditions"].items():
        key = STEP_13_NETWORK.get(name, name)
        checks[f"re-centered {name} == step 13"] = (same(entry["accuracy"], stress[key]["accuracy"])
                                                     and same(entry["gap"], stress[key]["gap_vs_clean"]))
    for name, entry in recentered["cheating"].items():
        checks[f"re-centered {name} dependence == step 13"] = same(entry["dependence"],
                                                                   stress[STEP_13_EYE[name]]["dependence"])
    checks["repair clean == step 13"] = same(repair["clean"], stress["clean, repair on"]["accuracy"])
    for name, entry in repair["conditions"].items():
        if name.startswith("C3") or name.startswith("C4"):
            checks[f"repair {name} == step 13"] = same(entry["accuracy"], stress[f"{name}, repair on"]["accuracy"])
    step_14 = old("live_self_paced")
    mine = recentered["self-paced"]["1 per minute"]
    checks["self-paced 1/min rates == step 14"] = all(
        abs(mine[k] - step_14["offline"][k]) < 1e-12 for k in ("false_per_minute", "hit_rate", "wrong_rate",
                                                   "random_hit_rate", "random_wrong_rate"))
    checks["self-paced 1/min commands == step 14, every subject"] = all(
        [[r, round(t * task.rate), c] for r, t, c in mine["commands"][s]] == step_14["10x"]["live commands"][str(s)]
        for s in mine["commands"])

    decoder = DECODERS["band power"]
    prepared = dict((s, p["clean"]) for s, m, p in map(_prepare, [(task, decoder, s, ["clean"])
                                                                  for s in task.subjects()]) if m is not None)
    ids = sorted(prepared)
    step_5 = old("live_decoding")["offline accuracy"]
    agree = True
    for train, test in make_folds(ids, {s: len(prepared[s]["labels"]) for s in ids}):
        fitted = decoder.fit([prepared[s] for s in train])
        for s in test:
            out = decoder.offline(fitted, prepared[s])["trials"]
            agree &= float(np.mean([y == p for y, p in out])) == step_5[str(s)]
    checks["band power offline, step 5 folds == step 5, every subject"] = agree
    return checks


def main():
    mne.set_log_level("error")
    task = PhysionetImagery()
    results = {}
    for label, decoder in DECODERS.items():
        print(f"\n{label}", flush=True)
        results[label] = run_benchmark(task, decoder, speeds=(1.0, 10.0),
                                       log=lambda m: print(f"  {m}", flush=True))
        r = results[label]
        print(f"  clean {r['clean']['mean']:.1%}, {r['minutes']:.1f} min")
        for name, check in r["checks"].items():
            print(f"  {name}: {check}", flush=True)
    output = Path("results/live_benchmark.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=1, default=int))
    results["reproduces earlier steps"] = reproduction(results, task)
    print("\nreproduces earlier steps")
    for name, ok in results["reproduces earlier steps"].items():
        print(f"  {name}: {ok}")
    output.write_text(json.dumps(results, indent=1, default=int))
    write_report(results)


def write_report(results):
    pages = [render(results[label]) for label in DECODERS]
    Path("results/live_readiness.md").write_text("\n\n".join(pages))


if __name__ == "__main__":
    sys.exit(main())
