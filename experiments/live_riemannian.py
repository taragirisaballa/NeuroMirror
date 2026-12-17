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
from neuromirror.decoding import summarize
from neuromirror.motor_imagery import LABELS, subject_files
from neuromirror.online import LiveRiemannDecoder
from neuromirror.riemann import RunningMean, covariances
from neuromirror.self_paced import window_ends
from self_paced import LENGTH, STEP
from stress_scenarios import RATE, SENSORIMOTOR


def subject_tangents(subject):
    mne.set_log_level("error")
    running, vectors, labels = RunningMean(len(SENSORIMOTOR)), [], []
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
            vectors.append(recentered(window_covs, trial_covs, trial_window, running)[1])
            labels += [label for _, label in cues]
    return subject, np.vstack(vectors), np.array(labels), names


def main():
    mne.set_log_level("error")
    subjects = [s for s in range(1, 110) if all(p.is_file() for p in subject_files(s))]
    with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as pool:
        loaded = {r[0]: r[1:] for r in pool.map(subject_tangents, subjects) if r}
    ids = sorted(loaded)
    channels = loaded[ids[0]][2]
    groups = np.array(ids)
    offline, models = {}, {}
    for train, test in GroupKFold(10).split(groups, groups, groups):
        model = linear().fit(np.vstack([loaded[s][0] for s in groups[train]]),
                             np.concatenate([loaded[s][1] for s in groups[train]]))
        for s in groups[test]:
            offline[int(s)] = model.predict(loaded[s][0])
            models[int(s)] = model
    truth = {s: loaded[s][1] for s in ids}
    scores = {s: float(np.mean(offline[s] == truth[s])) for s in ids}
    print(f"offline reference: {len(ids)} subjects, re-centered tangent space {summarize(scores)['mean']:.1%}")

    report = {"offline accuracy": scores}
    for speed, chosen in ((1.0, REAL_TIME), (FAST, ids)):
        live, decisions = {}, []
        began = time.monotonic()
        for subject in chosen:
            decoder = LiveRiemannDecoder(models[subject], channels, SENSORIMOTOR, RATE, speed=speed)
            with threadpool_limits(1):
                made, _ = stream_subject(subject, decoder, channels, speed)
            live[subject] = np.array([d["prediction"] for d in made])
            decisions += made
        mismatched = [s for s in chosen
                      if live[s].shape != offline[s].shape or not np.array_equal(live[s], offline[s])]
        report[f"{speed:g}x"] = {
            "subjects": len(chosen),
            "decisions": len(decisions),
            "mismatched subjects": mismatched,
            "live predictions": {s: live[s].tolist() for s in chosen},
            "latency": latency_table(decisions),
            "minutes": (time.monotonic() - began) / 60,
        }
        r = report[f"{speed:g}x"]
        print(f"\n{speed:g}x: {r['subjects']} subjects, {r['decisions']} decisions, "
              f"mismatched subjects: {mismatched or 'none'}, {r['minutes']:.1f} min", flush=True)
        for stage, values in r["latency"].items():
            print(f"  {stage:14} p50 {values['p50']:8.3f}  p99 {values['p99']:8.3f}  max {values['max']:8.3f}")
    fast, slow = report[f"{FAST:g}x"]["live predictions"], report["1x"]["live predictions"]
    report["speeds agree"] = all(fast[s] == slow[s] for s in REAL_TIME)
    print(f"\n1x and {FAST:g}x predictions identical for subjects {REAL_TIME}: {report['speeds agree']}")

    output = Path("results/live_riemannian.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.exit(main())
