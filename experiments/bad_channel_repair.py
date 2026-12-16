import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
from threadpoolctl import threadpool_limits

from neuromirror import open_recording
from neuromirror.bad_channels import BadChannelRepair
from neuromirror.decoding import summarize
from neuromirror.features import band_features
from neuromirror.motor_imagery import load_trials, subject_files
from neuromirror.scenarios import BadChannels
from stress_scenarios import BANDS, RATE, SENSORIMOTOR, evaluate, seed, train

TUNING = (1, 2, 3, 10, 50, 77)
ONSET = 60.0
FAILURES = {"C3 flat": [("C3", "flat")], "C4 noisy": [("C4", "noisy")],
            "C3 flat + C4 noisy": [("C3", "flat"), ("C4", "noisy")]}


def corruption(failures, onset):
    def build(recording):
        return [BadChannels.from_recording(recording, names=[name], mode=mode, onset=onset,
                                           seed=seed(recording)) for name, mode in failures]
    return build


CONDITIONS = {"clean": (None, [])}
for label, failures in FAILURES.items():
    CONDITIONS[f"{label} from start"] = (corruption(failures, 0.0), failures)
    CONDITIONS[f"{label} at {ONSET:g} s"] = (corruption(failures, ONSET), failures)


class Recorder:
    def __init__(self, names):
        self.repair = BadChannelRepair(RATE, names)
        self.runs = []

    def __call__(self, data):
        out = self.repair.apply(data)
        self.runs.append({"seconds": data.shape[1] / RATE, "changes": self.repair.changes})
        return out


def subject_data(job):
    subject, condition, repair = job
    mne.set_log_level("error")
    scenarios = CONDITIONS[condition][0]
    names = [c.name for c in open_recording(subject_files(subject)[0]).channels]
    loaded, runs = {}, None
    with threadpool_limits(1):
        for name, band in BANDS.items():
            recorder = Recorder(names) if repair else None
            trials, labels, channels, rate = load_trials(subject_files(subject), band=band,
                                                         method="causal", scenarios=scenarios,
                                                         cleaner=recorder)
            if rate != RATE:
                return None
            loaded[name] = trials[:, [channels.index(c) for c in SENSORIMOTOR]]
            if name == "wide" and recorder:
                runs = recorder.runs
    features = band_features(loaded["wide"], RATE, SENSORIMOTOR)[0]
    return subject, features, loaded["narrow"], labels, runs


def load(pool, subjects, condition, repair):
    results = [r for r in pool.map(subject_data, [(s, condition, repair) for s in subjects]) if r]
    data = ([r[1] for r in results], np.concatenate([r[2] for r in results]),
            [r[3] for r in results], [np.full(len(r[3]), r[0]) for r in results])
    return data, {r[0]: r[4] for r in results}


def detection(runs, failures, onset):
    targets = {name for name, _ in failures}
    delays, missed, other, minutes, flagged = [], 0, 0, 0.0, Counter()
    for subject, subject_runs in runs.items():
        if subject in TUNING:
            continue
        for run in subject_runs:
            minutes += run["seconds"] / 60
            raised = [c for c in run["changes"] if c["bad"]]
            for name in targets:
                hits = [c["time"] for c in raised if c["channel"] == name and c["time"] >= onset]
                if hits:
                    delays.append(hits[0] - onset)
                else:
                    missed += 1
            extra = [c["channel"] for c in raised if c["channel"] not in targets]
            other += len(extra)
            flagged.update(extra)
    summary = {"other_flags_per_minute": other / minutes, "most_flagged": flagged.most_common(8)}
    if targets:
        summary.update({"detected": len(delays), "missed": missed,
                        "delay_median": float(np.median(delays)) if delays else None,
                        "delay_p95": float(np.percentile(delays, 95)) if delays else None,
                        "delay_max": float(np.max(delays)) if delays else None})
    return summary


def main():
    mne.set_log_level("error")
    subjects = [s for s in range(1, 110) if all(p.is_file() for p in subject_files(s))]
    results = {}
    with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as pool:
        for repair in (False, True):
            method = "repair" if repair else "no repair"
            clean, clean_runs = load(pool, subjects, "clean", repair)
            folds = train(clean)
            results[method] = {}
            print(f"\n{method} ({len(clean[2])} subjects)", flush=True)
            for condition, (_, failures) in CONDITIONS.items():
                if condition == "clean":
                    data, runs = clean, clean_runs
                else:
                    data, runs = load(pool, subjects, condition, repair)
                entry = {"accuracy": evaluate(folds, data)}
                cells = []
                for decoder, scores in entry["accuracy"].items():
                    reference = results.get("no repair", {}).get("clean", entry)["accuracy"][decoder]
                    gap = summarize({k: v - reference[k] for k, v in scores.items()})
                    cells.append(f"{decoder} {summarize(scores)['mean']:.1%} "
                                 f"({gap['mean']:+.1%}, CI {gap['ci95'][0]:+.1%} to {gap['ci95'][1]:+.1%})")
                print(f"  {condition:28} " + "   ".join(cells), flush=True)
                if repair:
                    onset = ONSET if condition.endswith(" s") else 0.0
                    entry["detection"] = detection(runs, failures, onset)
                    print(f"  {'':28} detection {entry['detection']}", flush=True)
                results[method][condition] = entry

    output = Path("results/bad_channel_repair.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
