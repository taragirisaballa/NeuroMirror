import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from bad_channel_repair import FAILURES, ONSET, corruption
from decoder_comparison import linear
from eye_confounds import CONDITIONS as EYE
from network_dropouts import CHUNK, CONDITIONS as NETWORK
from neuromirror import open_recording
from neuromirror.bad_channels import BadChannelRepair
from neuromirror.decoding import summarize
from neuromirror.motor_imagery import LABELS, subject_files
from neuromirror.network import NetworkFaults
from neuromirror.online import LiveRiemannDecoder
from stress_scenarios import CONDITIONS as ARTIFACTS
from stress_scenarios import RATE, SENSORIMOTOR, seed

WINDOWS = {"0.5-3.5 s": (0.5, 3.5), "0-3 s": (0.0, 3.0)}


def spec(scenarios=None, repair=False, network=None, fill=True, window="0.5-3.5 s"):
    return {"scenarios": scenarios, "repair": repair, "network": network, "fill": fill,
            "window": window}


CONDITIONS = {"clean": spec(), "clean, repair on": spec(repair=True)}
CONDITIONS.update({name: spec(build) for name, build in ARTIFACTS.items() if name != "clean"})
for label, failures in FAILURES.items():
    for onset in (0.0, ONSET):
        when = "from start" if onset == 0 else f"at {onset:g} s"
        for repair in (False, True):
            CONDITIONS[f"{label} {when}{', repair on' if repair else ''}"] = spec(
                corruption(failures, onset), repair=repair)
for name, options in NETWORK.items():
    if options["loss"]:
        CONDITIONS[f"{name}, fill"] = spec(network=options)
        CONDITIONS[f"{name}, ignore gaps"] = spec(network=options, fill=False)
for window in WINDOWS:
    for name, build in EYE.items():
        CONDITIONS[f"{name}, {window}"] = spec(build, window=window)


VARIANTS = {
    "running mean (step 11)": {},
    "forget, 120 s memory": {"memory": 120.0},
    "forget, 60 s memory": {"memory": 60.0},
    "forget, 30 s memory": {"memory": 30.0},
    "restart on repair, 10 s": {"restart": 10.0},
}
DEFAULT = "running mean (step 11)"


class Capture:
    def __init__(self):
        self.rows = []

    def predict(self, X):
        self.rows.append(X[0].copy())
        return [0]


def stream(job):
    subject, name, variant = job
    mne.set_log_level("error")
    options = CONDITIONS[name]
    capture = Capture()
    names = [c.name for c in open_recording(subject_files(subject)[0]).channels]
    decoder = LiveRiemannDecoder(
        capture, names, SENSORIMOTOR, RATE, tmin=WINDOWS[options["window"]][0],
        tmax=WINDOWS[options["window"]][1], fill_gaps=options["fill"],
        cleaner=BadChannelRepair(RATE, names) if options["repair"] else None, **VARIANTS[variant])
    with threadpool_limits(1):
        for path in subject_files(subject):
            recording = open_recording(path)
            if recording.sampling_rate != RATE:
                return None
            data = recording.read(0, recording.n_samples)
            for scenario in options["scenarios"](recording) if options["scenarios"] else ():
                data = scenario.transform(data, 0)
            faults = (NetworkFaults.from_recording(recording, seed=seed(recording), **options["network"])
                      if options["network"] else None)
            stamps = 1000.0 + np.arange(recording.n_samples) / RATE
            cues = sorted((1000.0 + e.onset, e.label) for e in recording.events)
            decoder.start_run()
            for i in range(0, recording.n_samples, CHUNK):
                last = stamps[min(i + CHUNK, recording.n_samples) - 1]
                due = [c for c in cues if c[0] <= last]
                cues = cues[len(due):]
                decoder.push_events([c[1] for c in due], [c[0] for c in due])
                keep = np.ones(min(CHUNK, recording.n_samples - i), bool) if faults is None \
                    else faults.keep(i, i + CHUNK)
                if keep.any():
                    decoder.push_data(data[:, i : i + CHUNK][:, keep], stamps[i : i + CHUNK][keep], 0.0)
    rows = iter(capture.rows)
    labels = np.array([LABELS[d["label"]] for d in decoder.decisions])
    vectors = np.array([next(rows) if d["prediction"] is not None else np.full(len(SENSORIMOTOR) * (len(SENSORIMOTOR) + 1) // 2, np.nan)
                        for d in decoder.decisions])
    return subject, labels, vectors


def accuracy(predictions, labels, decided):
    return float(np.mean(np.where(decided, predictions == labels, 0.5)))


def evaluate(train_on, test_on, folds):
    scores = {}
    for train, test in folds:
        X = np.vstack([train_on[s][1][~np.isnan(train_on[s][1][:, 0])] for s in train])
        y = np.concatenate([train_on[s][0][~np.isnan(train_on[s][1][:, 0])] for s in train])
        model = linear().fit(X, y)
        for s in test:
            labels, vectors = test_on[s]
            decided = ~np.isnan(vectors[:, 0])
            predictions = np.full(len(labels), -1)
            if decided.any():
                predictions[decided] = model.predict(vectors[decided])
            scores[s] = accuracy(predictions, labels, decided)
    return scores


def gap(scores, reference):
    return summarize({s: scores[s] - reference[s] for s in scores})


def main():
    mne.set_log_level("error")
    subjects = [s for s in range(1, 110) if all(p.is_file() for p in subject_files(s))]
    features = {}
    with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as pool:
        for name in CONDITIONS:
            done = [r for r in pool.map(stream, [(s, name, DEFAULT) for s in subjects]) if r]
            features[name] = {r[0]: (r[1], r[2]) for r in done}
            print(f"streamed {name}", flush=True)
    ids = sorted(features["clean"])
    groups = np.array(ids)
    folds = [(groups[a].tolist(), groups[b].tolist()) for a, b in GroupKFold(10).split(groups, groups, groups)]

    clean = evaluate(features["clean"], features["clean"], folds)
    offline = json.loads(Path("results/live_riemannian.json").read_text())["offline accuracy"]
    exact = all(abs(clean[s] - offline[str(s)]) == 0 for s in ids)
    print(f"\nclean {summarize(clean)['mean']:.1%}, identical to the step 12 offline reference: {exact}")
    results = {"clean": summarize(clean), "clean matches step 12": exact}

    eye = {f"{e}, {w}" for e in EYE for w in WINDOWS}
    for name, options in CONDITIONS.items():
        if name == "clean" or name in eye:
            continue
        train_on = features["clean, repair on"] if options["repair"] else features["clean"]
        scores = evaluate(train_on, features[name], folds)
        entry = {"accuracy": summarize(scores), "gap_vs_clean": gap(scores, clean)}
        results[name] = entry
        low, high = entry["gap_vs_clean"]["ci95"]
        print(f"  {name:42} {entry['accuracy']['mean']:.1%}  gap {entry['gap_vs_clean']['mean']:+.1%} "
              f"(CI {low:+.1%} to {high:+.1%})", flush=True)

    print("\neye confounds: train on the condition, test on it and on clean data")
    for window in WINDOWS:
        reference = features[f"clean, {window}"]
        base = evaluate(reference, reference, folds)
        for name in EYE:
            if name == "clean":
                continue
            data = features[f"{name}, {window}"]
            same, transfer = evaluate(data, data, folds), evaluate(data, reference, folds)
            entry = {"same": summarize(same), "on_clean": summarize(transfer),
                     "clean_trained": summarize(base), "dependence": gap(transfer, base)}
            results[f"{name}, {window}"] = entry
            low, high = entry["dependence"]["ci95"]
            print(f"  {window:9} {name:28} same {entry['same']['mean']:.1%}  on clean "
                  f"{entry['on_clean']['mean']:.1%}  vs clean-trained {entry['clean_trained']['mean']:.1%}"
                  f"  dependence {entry['dependence']['mean']:+.1%} (CI {low:+.1%} to {high:+.1%})", flush=True)

    print("\nre-centering variants: clean and bad channels")
    bad = ["clean", "clean, repair on"] + [n for n in CONDITIONS if any(n.startswith(f) for f in FAILURES)
                                         and n not in ARTIFACTS]
    results["variants"] = {}
    with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as pool:
        for variant in VARIANTS:
            mine = {}
            for name in bad:
                if variant == DEFAULT:
                    mine[name] = features[name]
                else:
                    done = [r for r in pool.map(stream, [(s, name, variant) for s in subjects]) if r]
                    mine[name] = {r[0]: (r[1], r[2]) for r in done}
            own_clean = evaluate(mine["clean"], mine["clean"], folds)
            entry = {"clean": summarize(own_clean), "clean_vs_step_11": gap(own_clean, clean)}
            cells = [f"clean {entry['clean']['mean']:.1%}"]
            for name in bad[1:]:
                train_on = mine["clean, repair on"] if CONDITIONS[name]["repair"] else mine["clean"]
                scores = evaluate(train_on, mine[name], folds)
                entry[name] = {"accuracy": summarize(scores), "gap_vs_own_clean": gap(scores, own_clean),
                               "gap_vs_step_11_clean": gap(scores, clean)}
            worst = min(entry[n]["gap_vs_step_11_clean"]["mean"] for n in bad[1:])
            entry["worst_gap_vs_step_11_clean"] = worst
            results["variants"][variant] = entry
            print(f"\n  {variant}: clean {entry['clean']['mean']:.1%}, worst gap {worst:+.1%}", flush=True)
            for name in bad[1:]:
                g = entry[name]["gap_vs_step_11_clean"]
                print(f"    {name:42} {entry[name]['accuracy']['mean']:.1%}  gap {g['mean']:+.1%} "
                      f"(CI {g['ci95'][0]:+.1%} to {g['ci95'][1]:+.1%})", flush=True)

    output = Path("results/riemann_stress.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
