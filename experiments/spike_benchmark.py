import json
import sys
from pathlib import Path

from neuromirror.report import render_spikes
from neuromirror.spike_benchmark import SpikeTask, run_spike_benchmark

TASKS = {"area2": SpikeTask("data/raw/dandi/000127/sub-Han_desc-train_behavior+ecephys.nwb",
                            "Area2_Bump (DANDI 000127): monkey reaching, somatosensory area 2, hand velocity")}
EARLIER = {"Wiener filter": "Wiener filter", "Kalman filter": "Kalman filter",
           "Wiener filter, hardened": "Wiener filter, normalized, silence guard",
           "Kalman filter, hardened": "Kalman filter, normalized, silence guard"}
STRESS_NAMES = {"top 5 units die at 60 s": "dropout, top 5 units", "top 10 units die at 60 s": "dropout, top 10 units",
                "top 20 units die at 60 s": "dropout, top 20 units", "10% of spikes missed": "missed spikes 10%",
                "30% of spikes missed": "missed spikes 30%", "50% of spikes missed": "missed spikes 50%",
                "5 merged unit pairs": "merged units, 5 pairs", "10 merged unit pairs": "merged units, 10 pairs",
                "20 merged unit pairs": "merged units, 20 pairs"}


def reproduction(reports):
    step_17 = json.loads(Path("results/area2_live.json").read_text())["offline"]
    step_18 = json.loads(Path("results/spike_stress.json").read_text())
    checks = {}
    for name in ("Wiener filter", "Kalman filter"):
        checks[f"{name} clean == step 17"] = abs(reports[name]["clean"]["mean"] - step_17[name]["mean"]) < 1e-12
    for name, earlier in EARLIER.items():
        same = True
        for condition, entry in reports[name]["conditions"].items():
            if condition.startswith("packet loss"):
                continue
            old = step_18["offline"][STRESS_NAMES.get(condition, condition)][earlier]["mean"]
            same &= abs(entry["score"]["mean"] - old) < 1e-12
        checks[f"{name}: every scenario == step 18 ({earlier})"] = bool(same)
    for name in ("Wiener filter", "Kalman filter"):
        same = True
        for loss in ("1%", "5%", "20%"):
            old = step_18["network"][f"packet loss {loss}"][f"{name}"]["mean"]
            same &= abs(reports[name]["conditions"][f"packet loss {loss}, 50 ms bursts"]["score"]["mean"] - old) < 1e-12
        checks[f"{name}: packet loss == step 18"] = bool(same)
    return checks


def main(name="area2"):
    reports = run_spike_benchmark(TASKS[name], log=lambda m: print(f"  {m}", flush=True))
    results = {**reports, "reproduces earlier steps": reproduction(reports)}
    for check, ok in results["reproduces earlier steps"].items():
        print(f"  {check}: {ok}")
    Path(f"results/spike_benchmark_{name}.json").write_text(json.dumps(results, indent=1, default=int))
    Path(f"results/live_readiness_{name}.md").write_text("\n\n".join(render_spikes(r) for r in reports.values()))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
