import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
from threadpoolctl import threadpool_limits

from live_decoding import RATE, SENSORIMOTOR, offline_reference
from neuromirror import open_recording
from neuromirror.decoding import summarize
from neuromirror.features import band_features
from neuromirror.motor_imagery import LABELS, load_dataset, subject_files
from neuromirror.network import NetworkFaults
from neuromirror.online import LiveDecoder

CHUNK = 10
CONDITIONS = {
    "no loss": {"loss": 0.0},
    "1%, 50 ms bursts": {"loss": 0.01, "burst": 0.05},
    "5%, 50 ms bursts": {"loss": 0.05, "burst": 0.05},
    "10%, 50 ms bursts": {"loss": 0.10, "burst": 0.05},
    "1%, 500 ms bursts": {"loss": 0.01, "burst": 0.5},
    "5%, 500 ms bursts": {"loss": 0.05, "burst": 0.5},
}
POLICIES = {
    "ignore gaps": {"fill_gaps": False},
    "fill": {"fill_gaps": True},
    "fill, abstain over 10% missing": {"fill_gaps": True, "max_missing": 0.1},
}


def stream_run(decoder, path, faults):
    recording = open_recording(path)
    data = recording.read(0, recording.n_samples)
    stamps = 1000.0 + np.arange(recording.n_samples) / RATE
    cues = sorted((1000.0 + e.onset, e.label) for e in recording.events)
    decoder.start_run()
    for i in range(0, recording.n_samples, CHUNK):
        last = stamps[min(i + CHUNK, recording.n_samples) - 1]
        due = [c for c in cues if c[0] <= last]
        cues = cues[len(due):]
        decoder.push_events([c[1] for c in due], [c[0] for c in due])
        keep = faults.keep(i, i + CHUNK)
        if keep.any():
            decoder.push_data(data[:, i : i + CHUNK][:, keep], stamps[i : i + CHUNK][keep], 0.0)


def subject_runs(job):
    subject, setup, channels = job
    mne.set_log_level("error")
    model, prior = setup
    results = {}
    with threadpool_limits(1):
        for condition, options in CONDITIONS.items():
            for policy, settings in POLICIES.items():
                decoder = LiveDecoder(model, *prior, channels, SENSORIMOTOR,
                                      lambda t: band_features(t, RATE, SENSORIMOTOR)[0], RATE, **settings)
                for path in subject_files(subject):
                    stem = path.stem
                    seed = int(stem[1:4]) * 100 + int(stem[5:7])
                    faults = NetworkFaults.from_recording(open_recording(path), seed=seed, **options)
                    stream_run(decoder, path, faults)
                results[condition, policy] = [
                    (LABELS[d["label"]], d["prediction"], d.get("missing", 1.0)) for d in decoder.decisions
                ]
    return subject, results


def main():
    mne.set_log_level("error")
    trials, labels, subjects, channels, skipped = load_dataset(method="causal")
    reference, setups = offline_reference(trials, labels, subjects, channels)
    ids = [int(s[0]) for s in subjects]
    with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as pool:
        done = dict(pool.map(subject_runs, [(s, setups[s], channels) for s in ids]))

    summary = {}
    for condition in CONDITIONS:
        print(f"\n{condition}", flush=True)
        for policy in POLICIES:
            decided, coverage, effective, missing = {}, {}, {}, []
            for s in ids:
                rows = done[s][condition, policy]
                made = [(y, p) for y, p, _ in rows if p is not None]
                decided[s] = np.mean([y == p for y, p in made]) if made else 0.5
                coverage[s] = len(made) / len(rows)
                effective[s] = (sum(y == p for y, p in made) + 0.5 * (len(rows) - len(made))) / len(rows)
                missing += [m for _, p, m in rows if p is not None]
            entry = {"decided": summarize(decided), "coverage": summarize(coverage),
                     "abstained_as_chance": summarize(effective),
                     "mean_missing_in_decided": float(np.mean(missing))}
            summary[f"{condition} | {policy}"] = entry
            print(f"  {policy:31} accuracy on decided {entry['decided']['mean']:.1%}"
                  f"  decided {entry['coverage']['mean']:.1%}"
                  f"  counting abstentions as chance {entry['abstained_as_chance']['mean']:.1%}"
                  f"  missing per decided trial {entry['mean_missing_in_decided']:.1%}", flush=True)
        exact = all(
            [p for _, p, _ in done[s]["no loss", "fill"]] == [int(v) for v in reference[s]] for s in ids)
        if condition == "no loss":
            print(f"  no-loss fill matches offline step 5 exactly: {exact}", flush=True)
            summary["no loss matches offline"] = exact

    output = Path("results/network_dropouts.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    sys.exit(main())
