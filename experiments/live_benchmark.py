import json
import sys
from pathlib import Path

import mne
import numpy as np

from neuromirror.benchmark import CHEATS, _prepare, make_folds, run_benchmark
from neuromirror.datasets import LowCostImagery, MatrixSpeller, PhysionetBids, PhysionetImagery, SitStandImagery
from neuromirror.decoders import BandPowerDecoder, ErpDecoder, RecenteredDecoder
from neuromirror.report import render

DATASETS = {"physionet": PhysionetImagery, "ds004362": PhysionetBids, "ds003810": LowCostImagery,
            "ds005342": SitStandImagery, "ds006593": MatrixSpeller}


def decoders(task):
    setup = {"picks": task.picks, "rate": task.rate, "trial": task.trial}
    if isinstance(task, MatrixSpeller):
        return {"ERP": ErpDecoder(**setup)}
    return {"band power": BandPowerDecoder(**setup), "re-centered": RecenteredDecoder(**setup),
            "re-centered, repair": RecenteredDecoder(repair=True, **setup)}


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

    decoder = decoders(task)["band power"]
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


def main(name="physionet"):
    mne.set_log_level("error")
    task = DATASETS[name]()
    lsl = {} if name == "physionet" else {"lsl_subjects": task.subjects()[:1]}
    suffix = "" if name == "physionet" else f"_{name}"
    results = {}
    for label, decoder in decoders(task).items():
        print(f"\n{label}", flush=True)
        results[label] = run_benchmark(task, decoder, speeds=(1.0, 10.0), **lsl,
                                       log=lambda m: print(f"  {m}", flush=True))
        r = results[label]
        print(f"  clean {r['clean']['mean']:.1%}, {r['minutes']:.1f} min")
        for check, outcome in r["checks"].items():
            print(f"  {check}: {outcome}", flush=True)
    output = Path(f"results/live_benchmark{suffix}.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=1, default=int))
    write_report(results, suffix)
    if name == "ds004362":
        results["matches the EDF run"] = same_as_edf(results)
        print("\nmatches the EDF run")
        for check, ok in results["matches the EDF run"].items():
            print(f"  {check}: {ok}")
        output.write_text(json.dumps(results, indent=1, default=int))
    if name != "physionet":
        return
    results["reproduces earlier steps"] = reproduction(results, task)
    print("\nreproduces earlier steps")
    for check, ok in results["reproduces earlier steps"].items():
        print(f"  {check}: {ok}")
    output.write_text(json.dumps(results, indent=1, default=int))


def same_as_edf(results):
    edf = old("live_benchmark")
    checks = {}
    for label, report in results.items():
        if label not in edf:
            continue
        mine, theirs = report["offline accuracy"], edf[label]["offline accuracy"]
        checks[f"{label}: offline accuracy, every subject"] = all(mine[s] == theirs[str(s)] for s in mine) \
            and len(mine) == len(theirs)
        checks[f"{label}: clean"] = same(report["clean"], edf[label]["clean"])
        for name, entry in report["conditions"].items():
            checks[f"{label}: {name}"] = same(entry["accuracy"], edf[label]["conditions"][name]["accuracy"])
        for name, entry in report["cheating"].items():
            checks[f"{label}: {name}"] = same(entry["dependence"], edf[label]["cheating"][name]["dependence"])
    return checks


def write_report(results, suffix=""):
    pages = [render(report) for label, report in results.items() if label != "reproduces earlier steps"]
    Path(f"results/live_readiness{suffix}.md").write_text("\n\n".join(pages))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
