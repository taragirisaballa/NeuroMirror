import json
import multiprocessing
import sys
import time
from pathlib import Path

import mne
import numpy as np
from mne_lsl.lsl import local_clock
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from neuromirror import open_recording
from neuromirror.decoding import gradient_boosting, summarize
from neuromirror.features import band_features, running_standardize
from neuromirror.motor_imagery import load_dataset, subject_files
from neuromirror.online import LiveDecoder
from neuromirror.receiver import _open
from neuromirror.replay import Replay

RATE = 160.0
SENSORIMOTOR = [p + s for p in ("Fc", "C", "Cp") for s in ("5", "3", "1", "z", "2", "4", "6")]
REAL_TIME = (1, 42, 104)
FAST = 10.0
STAGES = ("chunk_wait_ms", "transport_ms", "clean_ms", "features_ms", "scale_ms", "model_ms", "total_ms")


def send(subject, speed, results):
    mne.set_log_level("error")
    lateness = []
    for path in subject_files(subject):
        replay = Replay(open_recording(path), speed=speed, name=f"live-{path.stem}-{speed:g}")
        replay.run()
        lateness.append(replay.log.lateness * 1e3)
    results.put(np.concatenate(lateness))


def receive_run(decoder, path, speed):
    expected = open_recording(path).n_samples
    data_inlet = _open(f"live-{path.stem}-{speed:g}", 30.0)
    info = data_inlet.get_sinfo(timeout=30.0)
    events_inlet = _open(info.desc.child_value("events_stream"), 30.0)
    decoder.start_run()
    deadline = time.monotonic() + 60.0 + expected / RATE / speed
    while decoder.buffer.count < expected:
        labels, stamps = events_inlet.pull_chunk(timeout=0.0)
        if stamps.size:
            decoder.push_events([label[0] for label in labels], np.array(stamps, copy=True))
        chunk, stamps = data_inlet.pull_chunk(timeout=0.0)
        arrival = local_clock()
        if stamps.size:
            decoder.push_data(np.ascontiguousarray(np.array(chunk, copy=True).T),
                              np.array(stamps, copy=True), arrival)
        elif time.monotonic() > deadline:
            raise TimeoutError(f"{path.name}: got {decoder.buffer.count} of {expected} samples")
        else:
            time.sleep(0.0005)
    names = info.get_channel_names()
    del data_inlet, events_inlet
    return names


def band_power_decoder(setup, channels, speed):
    model, prior = setup
    return LiveDecoder(model, *prior, channels, SENSORIMOTOR,
                       lambda t: band_features(t, RATE, SENSORIMOTOR)[0], RATE, speed=speed)


def stream_subject(subject, decoder, channels, speed):
    results = multiprocessing.get_context("spawn").Queue()
    sender = multiprocessing.get_context("spawn").Process(target=send, args=(subject, speed, results))
    sender.start()
    for path in subject_files(subject):
        names = receive_run(decoder, path, speed)
        if names != channels:
            raise ValueError(f"{path.name}: stream channels differ from the recording")
    lateness = results.get(timeout=60.0)
    sender.join(timeout=30.0)
    if sender.exitcode != 0:
        raise RuntimeError(f"sender for subject {subject} exited with {sender.exitcode}")
    return decoder.decisions, lateness


def offline_reference(trials, labels, subjects, channels):
    picks = [channels.index(name) for name in SENSORIMOTOR]
    per_subject = [band_features(t[:, picks], RATE, SENSORIMOTOR)[0] for t in trials]
    X, y = np.vstack(per_subject), np.concatenate(labels)
    groups = np.concatenate(subjects)
    starts = np.cumsum([0] + [len(f) for f in per_subject])
    predictions, setups = np.empty_like(y), {}
    for train, test in GroupKFold(10).split(X, y, groups):
        prior = (X[train].mean(axis=0), X[train].std(axis=0))
        scaled = np.vstack([running_standardize(f, *prior) for f in per_subject])
        model = gradient_boosting().fit(scaled[train], y[train])
        predictions[test] = model.predict(scaled[test])
        for subject in np.unique(groups[test]):
            setups[int(subject)] = (model, prior)
    by_subject = {int(s[0]): predictions[a:b] for s, a, b in zip(subjects, starts, starts[1:])}
    return by_subject, setups


def latency_table(decisions):
    rows = {
        "chunk_wait_ms": [(d["chunk_due"] - d["last_sample_due"]) * 1e3 for d in decisions],
        "transport_ms": [(d["arrival"] - d["chunk_due"]) * 1e3 for d in decisions],
    }
    for stage in ("clean_ms", "features_ms", "scale_ms", "model_ms"):
        rows[stage] = [d[stage] for d in decisions]
    rows["total_ms"] = [sum(rows[s][i] for s in STAGES[:-1]) for i in range(len(decisions))]
    return {s: {p: float(np.percentile(rows[s], q)) for p, q in (("p50", 50), ("p99", 99), ("max", 100))}
            for s in STAGES}


def main():
    mne.set_log_level("error")
    trials, labels, subjects, channels, _ = load_dataset((1.0, 40.0), "causal")
    offline, setups = offline_reference(trials, labels, subjects, channels)
    truth = {int(s[0]): l for s, l in zip(subjects, labels)}
    scores = {s: float(np.mean(offline[s] == truth[s])) for s in offline}
    print(f"offline reference: {len(offline)} subjects, gradient boosting {summarize(scores)['mean']:.1%}")

    report = {"offline accuracy": scores}
    for speed, chosen in ((1.0, REAL_TIME), (FAST, sorted(offline))):
        live, decisions, lateness = {}, [], []
        began = time.monotonic()
        for subject in chosen:
            with threadpool_limits(1):
                made, late = stream_subject(subject, band_power_decoder(setups[subject], channels, speed),
                                            channels, speed)
            live[subject] = np.array([d["prediction"] for d in made])
            decisions += made
            lateness.append(late)
        mismatched = [s for s in chosen
                      if live[s].shape != offline[s].shape or not np.array_equal(live[s], offline[s])]
        late = np.concatenate(lateness)
        report[f"{speed:g}x"] = {
            "subjects": len(chosen),
            "decisions": len(decisions),
            "mismatched subjects": mismatched,
            "live accuracy": {s: float(np.mean(live[s] == truth[s])) for s in chosen},
            "live predictions": {s: live[s].tolist() for s in chosen},
            "sender lateness ms": {"p50": float(np.median(late)), "p99": float(np.percentile(late, 99)),
                                   "max": float(late.max())},
            "latency": latency_table(decisions),
            "minutes": (time.monotonic() - began) / 60,
        }
        r = report[f"{speed:g}x"]
        print(f"\n{speed:g}x: {r['subjects']} subjects, {r['decisions']} decisions, "
              f"mismatched subjects: {mismatched or 'none'}, {r['minutes']:.1f} min")
        print(f"  sender lateness p50 {r['sender lateness ms']['p50']:.3f} ms, "
              f"p99 {r['sender lateness ms']['p99']:.3f} ms, max {r['sender lateness ms']['max']:.1f} ms")
        for stage, values in r["latency"].items():
            print(f"  {stage:14} p50 {values['p50']:8.3f}  p99 {values['p99']:8.3f}  max {values['max']:8.3f}")
    fast, slow = report[f"{FAST:g}x"]["live predictions"], report["1x"]["live predictions"]
    same = all(fast[s] == slow[s] for s in REAL_TIME)
    print(f"\n1x and {FAST:g}x predictions identical for subjects {REAL_TIME}: {same}")
    report["speeds agree"] = same

    output = Path("results/live_decoding.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.exit(main())
