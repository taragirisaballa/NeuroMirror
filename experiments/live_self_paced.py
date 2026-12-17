import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from decoder_comparison import BROAD, TRIAL, linear, prepare, recentered
from live_decoding import FAST, REAL_TIME, latency_table, stream_subject
from neuromirror import open_recording
from neuromirror.motor_imagery import LABELS, subject_files
from neuromirror.online import LiveRiemannDecoder
from neuromirror.riemann import RunningMean, covariances
from neuromirror.self_paced import CusumTrigger, run_trigger, score_commands, window_ends, window_labels
from self_paced import LENGTH, REFRACTORY, STEP, Event, trigger_results
from stress_scenarios import RATE, SENSORIMOTOR

TARGET = "CUSUM | 1 per minute"


def subject_data(subject):
    mne.set_log_level("error")
    running, runs = RunningMean(len(SENSORIMOTOR)), []
    with threadpool_limits(1):
        for path in subject_files(subject):
            recording = open_recording(path)
            if recording.sampling_rate != RATE:
                return None
            names = [c.name for c in recording.channels]
            data = prepare(recording.read(0, recording.n_samples), BROAD,
                           [names.index(c) for c in SENSORIMOTOR])
            ends = window_ends(recording.n_samples, LENGTH, STEP)
            cues = [(round(e.onset * RATE), LABELS[e.label]) for e in recording.events
                    if e.label in LABELS and round(e.onset * RATE) + TRIAL[1] <= recording.n_samples]
            trial_window = np.searchsorted(ends, [c + TRIAL[1] for c, _ in cues], side="right") - 1
            window_covs = covariances(np.stack([data[:, e - LENGTH : e] for e in ends]))
            trial_covs = covariances(np.stack([data[:, c + TRIAL[0] : c + TRIAL[1]] for c, _ in cues]))
            windows, trials = recentered(window_covs, trial_covs, trial_window, running)
            runs.append({"features": windows, "trials": trials,
                         "trial_labels": np.array([label for _, label in cues]),
                         "labels": window_labels(ends, LENGTH, RATE, recording.events),
                         "ends": ends, "times": ends / RATE,
                         "events": [(e.onset, e.duration, e.label) for e in recording.events],
                         "duration": recording.n_samples / RATE})
    return subject, runs, names


def score(runs, commands):
    total = {"tasks": 0, "hits": 0, "wrong": 0, "false": 0, "rest_minutes": 0.0}
    for r, run in enumerate(runs):
        mine = [(sample / RATE, c) for k, sample, c in commands if k == r]
        result = score_commands(mine, [Event(*e) for e in run["events"]], run["duration"])
        for key in total:
            total[key] += result[key]
    return total


def main():
    mne.set_log_level("error")
    subjects = [s for s in range(1, 110) if all(p.is_file() for p in subject_files(s))]
    with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as pool:
        done = [r for r in pool.map(subject_data, subjects) if r]
    loaded = {s: runs for s, runs, _ in done}
    channels = done[0][2]
    ids = sorted(loaded)
    groups = np.array(ids)
    folds = list(GroupKFold(10).split(groups, groups, groups))

    setups = {}
    for k, (train, test) in enumerate(folds):
        train_runs = [r for s in groups[train] for r in loaded[s]]
        trial_model = linear().fit(np.vstack([r["trials"] for r in train_runs]),
                                   np.concatenate([r["trial_labels"] for r in train_runs]))
        window_model = linear().fit(np.vstack([r["features"][r["labels"] >= 0] for r in train_runs]),
                                    np.concatenate([r["labels"][r["labels"] >= 0] for r in train_runs]))
        for s in groups[test]:
            for run in loaded[s]:
                run["proba"] = window_model.predict_proba(run["features"])
            setups[int(s)] = (trial_model, window_model, k)
    calibration = trigger_results(loaded, ids, folds)[TARGET]
    print(f"offline: false {calibration['false_per_minute']:.2f}/min, hit {calibration['hit_rate']:.1%}, "
          f"wrong class {calibration['wrong_rate']:.1%}", flush=True)

    offline = {}
    for s in ids:
        trial_model, _, k = setups[s]
        threshold = calibration["thresholds"][k]
        commands = []
        for r, run in enumerate(loaded[s]):
            commands += [(r, round(t * RATE), c) for t, c in
                         run_trigger(CusumTrigger(threshold, refractory=REFRACTORY), run["proba"], run["times"])]
        trials = np.concatenate([trial_model.predict(run["trials"]) for run in loaded[s]])
        offline[s] = (commands, trials)

    report = {"offline": calibration}
    for speed, chosen in ((1.0, REAL_TIME), (FAST, ids)):
        live_commands, live_trials, windows = {}, {}, []
        began = time.monotonic()
        for s in chosen:
            trial_model, window_model, k = setups[s]
            decoder = LiveRiemannDecoder(trial_model, channels, SENSORIMOTOR, RATE, speed=speed,
                                         window_model=window_model,
                                         trigger=CusumTrigger(calibration["thresholds"][k], refractory=REFRACTORY))
            with threadpool_limits(1):
                made, _ = stream_subject(s, decoder, channels, speed)
            live_commands[s] = [(c["run"], c["sample"], c["command"]) for c in decoder.commands]
            live_trials[s] = np.array([d["prediction"] for d in made])
            windows += decoder.windows
        command_mismatch = [s for s in chosen if live_commands[s] != offline[s][0]]
        trial_mismatch = [s for s in chosen if not np.array_equal(live_trials[s], offline[s][1])]
        totals = {key: sum(score(loaded[s], live_commands[s])[key] for s in chosen)
                  for key in ("tasks", "hits", "wrong", "false", "rest_minutes")}
        r = report[f"{speed:g}x"] = {
            "subjects": len(chosen),
            "commands": sum(len(v) for v in live_commands.values()),
            "windows": len(windows),
            "subjects with different commands": command_mismatch,
            "subjects with different trial decisions": trial_mismatch,
            "live false_per_minute": totals["false"] / totals["rest_minutes"],
            "live hit_rate": totals["hits"] / totals["tasks"],
            "live wrong_rate": totals["wrong"] / totals["tasks"],
            "window latency": latency_table(windows),
            "live commands": {s: live_commands[s] for s in chosen},
            "minutes": (time.monotonic() - began) / 60,
        }
        print(f"\n{speed:g}x: {r['subjects']} subjects, {r['windows']} windows, {r['commands']} commands, "
              f"different commands: {command_mismatch or 'none'}, different trial decisions: "
              f"{trial_mismatch or 'none'}, {r['minutes']:.1f} min", flush=True)
        print(f"  live: false {r['live false_per_minute']:.2f}/min, hit {r['live hit_rate']:.1%}, "
              f"wrong class {r['live wrong_rate']:.1%}")
        for stage, values in r["window latency"].items():
            print(f"  {stage:14} p50 {values['p50']:8.3f}  p99 {values['p99']:8.3f}  max {values['max']:8.3f}")
    fast, slow = report[f"{FAST:g}x"]["live commands"], report["1x"]["live commands"]
    report["speeds agree"] = all(fast[s] == slow[s] for s in REAL_TIME)
    print(f"\n1x and {FAST:g}x commands identical for subjects {REAL_TIME}: {report['speeds agree']}")

    output = Path("results/live_self_paced.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=1, default=int))


if __name__ == "__main__":
    sys.exit(main())
