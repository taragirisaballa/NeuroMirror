import itertools
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor

import mne
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from .decoding import summarize
from .network import NetworkFaults
from .scenarios import BadChannels, Blinks, CueBlinks, Drift, LineNoise, Muscle, Saccades
from .self_paced import CusumTrigger, run_trigger, score_commands
from .speller import letter_report, same_letters, spell

START = 1000.0
CHUNK = 10
ONSET = 60.0
STAGES = ("chunk_wait_ms", "transport_ms", "clean_ms", "features_ms", "scale_ms", "model_ms", "total_ms")


def _bad(failures, onset):
    return [(BadChannels, {"names": [name], "mode": mode, "onset": onset}) for name, mode in failures]


ARTIFACTS = {f"{name} {size:g} uV": [(kind, {"amplitude": size * 1e-6})]
             for name, kind, sizes in (("blinks", Blinks, (75, 150, 300)), ("muscle", Muscle, (10, 30, 90)),
                                       ("line noise", LineNoise, (20, 100, 500)),
                                       ("drift", Drift, (50, 200, 800)))
             for size in sizes}
FAILURES = {"C3 flat": [("C3", "flat")], "C4 noisy": [("C4", "noisy")],
            "C3 flat + C4 noisy": [("C3", "flat"), ("C4", "noisy")]}
BAD_CHANNELS = {f"{label} {when}": _bad(failures, onset) for label, failures in FAILURES.items()
                for when, onset in (("from start", 0.0), (f"at {ONSET:g} s", ONSET))}
NETWORK = {f"loss {loss:.0%}, {burst * 1e3:g} ms bursts": {"loss": loss, "burst": burst}
           for loss, burst in ((0.01, 0.05), (0.05, 0.05), (0.10, 0.05), (0.01, 0.5), (0.05, 0.5))}
CHEATS = {
    "cue blinks 150 uV": [(CueBlinks, {"amplitude": 150e-6})],
    "blinks mostly on one class 150 uV": [(CueBlinks, {"amplitude": 150e-6, "probability": "biased"})],
    "saccades 25 uV": [(Saccades, {"amplitude": 25e-6})],
    "saccades 50 uV": [(Saccades, {"amplitude": 50e-6})],
    "saccades 100 uV": [(Saccades, {"amplitude": 100e-6})],
}
TARGETS = (0.5, 1.0, 2.0)
GRID = np.geomspace(0.2, 60, 40)
REFRACTORY = 4
CHECK_SUBJECTS = (1, 42, 104)


def condition(name):
    if name == "clean":
        return [], None
    if name in NETWORK:
        return [], NETWORK[name]
    return {**ARTIFACTS, **BAD_CHANNELS, **CHEATS}[name], None


def corrupt(runs, name, task):
    scenarios, _ = condition(name)
    if not scenarios:
        return runs
    out = []
    for run in runs:
        built = []
        for kind, options in scenarios:
            if options.get("probability") == "biased":
                options = {**options, "probability": {label: 0.8 if value == 0 else 0.2
                                                      for label, value in task.classes.items()}}
            if kind is LineNoise:
                options = {"frequency": getattr(task, "line_frequency", 60.0), **options}
            if kind is CueBlinks:
                options = {"labels": tuple(task.classes), **options}
            if kind is Saccades:
                options = {"directions": [(label, -1.0 if value == 0 else 1.0)
                                          for label, value in task.classes.items()],
                           "hold": getattr(task, "saccade_hold", 4.0), **options}
            built.append(kind.from_recording(run, seed=run.seed, **options))
        out.append(run.transformed(built))
    return out


def stream_runs(live, runs, chunks=CHUNK, network=None):
    sizes = itertools.cycle([chunks] if np.isscalar(chunks) else chunks)
    for run in runs:
        rate = run.sampling_rate
        faults = None if network is None else NetworkFaults.from_recording(run, seed=run.seed, **network)
        stamps = START + np.arange(run.n_samples) / rate
        cues = sorted((START + e.onset, e.label) for e in run.events)
        live.start_run()
        i = 0
        while i < run.n_samples:
            size = next(sizes)
            last = stamps[min(i + size, run.n_samples) - 1]
            due = [c for c in cues if c[0] <= last]
            cues = cues[len(due):]
            live.push_events([c[1] for c in due], [c[0] for c in due])
            keep = np.ones(min(size, run.n_samples - i), bool) if faults is None else faults.keep(i, i + size)
            if keep.any():
                live.push_data(run.data[:, i : i + size][:, keep], stamps[i : i + size][keep], 0.0)
            i += size
    return live


def _usable(task, subject):
    runs = task.runs(subject)
    return runs if all(r.sampling_rate == task.rate for r in runs) else None


def _prepare(job):
    task, decoder, subject, names = job
    mne.set_log_level("error")
    with threadpool_limits(1):
        runs = _usable(task, subject)
        if runs is None:
            return subject, None, None
        meta = [{"events": r.events, "duration": r.n_samples / r.sampling_rate} for r in runs]
        return subject, meta, {n: decoder.prepare(corrupt(runs, n, task), task) for n in names}


def _prepare_calibrated(job):
    task, decoder, subject, fitted = job
    mne.set_log_level("error")
    with threadpool_limits(1):
        return subject, decoder.prepare(task.runs(subject), task, fitted)


def _stream(job):
    task, decoder, subject, plan = job
    mne.set_log_level("error")
    out = {}
    with threadpool_limits(1):
        runs = task.runs(subject)
        for key, name, fitted, chunks in plan:
            live = decoder.stream(fitted, runs[0].names, task)
            stream_runs(live, corrupt(runs, name, task), chunks, condition(name)[1])
            out[key] = decoder.live_outputs(live, task.classes)
    return subject, out


def make_folds(ids, trials=None, k=10):
    groups = np.array(ids)
    if trials is None:
        return [(groups[a].tolist(), groups[b].tolist()) for a, b in GroupKFold(k).split(groups, groups, groups)]
    rows = np.repeat(groups, [trials[s] for s in ids])
    return [(np.unique(rows[a]).tolist(), np.unique(rows[b]).tolist())
            for a, b in GroupKFold(k).split(rows, rows, rows)]


def trial_accuracy(outputs, balanced=False):
    labels = np.array([y for y, _ in outputs["trials"]])
    correct = np.array([0.5 if p is None else float(p == y) for y, p in outputs["trials"]])
    if not balanced:
        return float(correct.mean())
    return float(np.mean([correct[labels == y].mean() for y in np.unique(labels)]))


def paired(scores, reference):
    return summarize({s: scores[s] - reference[s] for s in scores})


def difference(a, b):
    if a["trials"] != b["trials"] or [w[:2] for w in a["windows"]] != [w[:2] for w in b["windows"]]:
        return None
    return max((float(np.abs(np.asarray(p) - np.asarray(q)).max())
                for (_, _, p), (_, _, q) in zip(a["windows"], b["windows"])), default=0.0)


def compare(pairs, tolerance=1e-9):
    gaps = {s: difference(a, b) for s, (a, b) in pairs.items()}
    return {"subjects": len(gaps), "different": [s for s, g in gaps.items() if g is None or g > tolerance],
            "largest probability difference": max((g for g in gaps.values() if g is not None), default=0.0)}


def window_runs(outputs, meta, rate):
    runs = []
    for r, info in enumerate(meta):
        mine = [(s, p) for k, s, p in outputs["windows"] if k == r]
        runs.append({"proba": np.array([p for _, p in mine]),
                     "times": np.array([s / rate for s, _ in mine]), **info})
    return runs


def commands(runs, threshold):
    return [run_trigger(CusumTrigger(threshold, refractory=REFRACTORY), run["proba"], run["times"])
            for run in runs]


def score(runs, made, states):
    total = {"tasks": 0, "hits": 0, "wrong": 0, "false": 0, "rest_minutes": 0.0, "delays": []}
    for run, mine in zip(runs, made):
        result = score_commands(mine, run["events"], run["duration"], states=states)
        for key in total:
            total[key] += result[key]
    return total


def random_rates(runs_by_subject, counts, states, seed=0):
    rng = np.random.default_rng(seed)
    hits = wrong = tasks = 0
    for s, count in counts.items():
        runs = runs_by_subject[s]
        for _ in range(20):
            for run in runs:
                n = rng.binomial(count, 1 / len(runs))
                made = sorted(zip(rng.uniform(1.0, run["duration"], n).tolist(), rng.integers(1, 3, n).tolist()))
                result = score_commands(made, run["events"], run["duration"], states=states)
                hits, wrong, tasks = hits + result["hits"], wrong + result["wrong"], tasks + result["tasks"]
    return hits / tasks, wrong / tasks


def self_paced(runs_by_subject, folds, states):
    ids = sorted(runs_by_subject)
    table = {}
    for value in GRID:
        table[float(value)] = {s: score(runs_by_subject[s], commands(runs_by_subject[s], value), states)
                               for s in ids}
    results = {}
    for target in TARGETS:
        totals = dict.fromkeys(("tasks", "hits", "wrong", "false", "rest_minutes"), 0)
        delays, thresholds, counts, issued = [], [], {}, {}
        for train, test in folds:
            threshold = float(GRID[-1])
            for value in GRID:
                rows = [table[float(value)][s] for s in train]
                if sum(r["false"] for r in rows) / sum(r["rest_minutes"] for r in rows) <= target:
                    threshold = float(value)
                    break
            thresholds.append(threshold)
            for s in test:
                made = commands(runs_by_subject[s], threshold)
                mine = score(runs_by_subject[s], made, states)
                issued[s] = [(r, t, c) for r, run in enumerate(made) for t, c in run]
                counts[s] = mine["hits"] + mine["wrong"] + mine["false"]
                delays += mine["delays"]
                for key in totals:
                    totals[key] += mine[key]
        chance_hit, chance_wrong = random_rates(runs_by_subject, {s: counts[s] for s in ids}, states)
        results[f"{target:g} per minute"] = {
            "false_per_minute": totals["false"] / totals["rest_minutes"],
            "hit_rate": totals["hits"] / totals["tasks"], "wrong_rate": totals["wrong"] / totals["tasks"],
            "random_hit_rate": chance_hit, "random_wrong_rate": chance_wrong,
            "median_delay": float(np.median(delays)) if delays else None,
            "thresholds": thresholds, "commands": issued,
        }
    return results


def latency_table(records):
    rows = {"chunk_wait_ms": [(d["chunk_due"] - d["last_sample_due"]) * 1e3 for d in records],
            "transport_ms": [(d["arrival"] - d["chunk_due"]) * 1e3 for d in records]}
    for stage in STAGES[2:-1]:
        rows[stage] = [d[stage] for d in records]
    rows["total_ms"] = [sum(rows[s][i] for s in STAGES[:-1]) for i in range(len(records))]
    return {s: {p: float(np.percentile(rows[s], q)) for p, q in (("p50", 50), ("p99", 99), ("max", 100))}
            for s in STAGES}


DISCOVERY, ATTEMPTS = 20.0, 4


def _send(task, subject, speed, tag):
    from .replay import Replay
    mne.set_log_level("error")
    for i, recording in enumerate(task.recordings(subject)):
        Replay(recording, speed=speed, name=f"{tag}-{i}").run(wait_for_receiver=DISCOVERY * ATTEMPTS + 30.0)


def _discover(name):
    from .receiver import _open
    for attempt in range(ATTEMPTS):
        try:
            return _open(name, DISCOVERY)
        except TimeoutError:
            if attempt == ATTEMPTS - 1:
                raise


def _receive(live, name, expected, rate, speed):
    from mne_lsl.lsl import local_clock
    data_inlet = _discover(name)
    info = data_inlet.get_sinfo(timeout=30.0)
    events_inlet = _discover(info.desc.child_value("events_stream"))
    live.start_run()
    deadline = time.monotonic() + 60.0 + expected / rate / speed
    while live.buffer.count < expected:
        labels, stamps = events_inlet.pull_chunk(timeout=0.0)
        if stamps.size:
            live.push_events([label[0] for label in labels], np.array(stamps, copy=True))
        chunk, stamps = data_inlet.pull_chunk(timeout=0.0)
        arrival = local_clock()
        if stamps.size:
            live.push_data(np.ascontiguousarray(np.array(chunk, copy=True).T), np.array(stamps, copy=True), arrival)
        elif time.monotonic() > deadline:
            raise TimeoutError(f"{name}: got {live.buffer.count} of {expected} samples")
        else:
            time.sleep(0.0005)
    del data_inlet, events_inlet


def stream_lsl(task, decoder, fitted, subject, speed=1.0):
    recordings = task.recordings(subject)
    tag = f"benchmark-{os.getpid()}-{subject}-{speed:g}"
    context = multiprocessing.get_context("spawn")
    sender = context.Process(target=_send, args=(task, subject, speed, tag))
    sender.start()
    live = decoder.stream(fitted, [c.name for c in recordings[0].channels], task, speed=speed)
    with threadpool_limits(1):
        for i, recording in enumerate(recordings):
            _receive(live, f"{tag}-{i}", recording.n_samples, task.rate, speed)
    sender.join(timeout=30.0)
    if sender.exitcode != 0:
        raise RuntimeError(f"sender for subject {subject} exited with {sender.exitcode}")
    return live


def run_benchmark(task, decoder, workers=None, lsl_subjects=CHECK_SUBJECTS, speeds=(1.0,), trial_folds=False,
                  n_folds=10, conditions=None, cheats=None, log=print):
    workers = workers or max(1, os.cpu_count() - 1)
    began = time.monotonic()
    tested = ["clean", *(conditions if conditions is not None else [*ARTIFACTS, *BAD_CHANNELS, *NETWORK])]
    cheats = list(CHEATS) if cheats is None else list(cheats)
    channels = {c.name for c in task.runs(task.subjects()[0])[0].channels}
    missing = [n for n in tested if any(name not in channels for kind, options in condition(n)[0]
                                        if kind is BadChannels for name in options["names"])]
    tested = [n for n in tested if n not in missing]
    trained_on = ["clean", *cheats]
    with ProcessPoolExecutor(workers) as pool:
        done = list(pool.map(_prepare, [(task, decoder, s, trained_on) for s in task.subjects()]))
        skipped = sorted(s for s, meta, _ in done if meta is None)
        meta = {s: m for s, m, _ in done if m is not None}
        prepared = {s: p for s, _, p in done if p is not None}
        ids = sorted(prepared)
        trials = {s: len(prepared[s]["clean"]["labels"]) for s in ids} if trial_folds else None
        folds = make_folds(ids, trials, n_folds)
        log(f"prepared {len(ids)} subjects ({len(skipped)} skipped: wrong sampling rate)")

        fitted = {}
        for k, (train, test) in enumerate(folds):
            for name in trained_on:
                model = decoder.fit([prepared[s][name] for s in train])
                for s in test:
                    fitted[s, name] = model
        log("trained")
        tested_on = {s: prepared[s]["clean"] for s in ids}
        if decoder.calibrated:
            tested_on = dict(pool.map(_prepare_calibrated, [(task, decoder, s, fitted[s, "clean"]) for s in ids]))

        plans = []
        for s in ids:
            plan = [(name, name, fitted[s, "clean"], CHUNK) for name in tested]
            plan += [(f"{c} | trained on it, tested clean", "clean", fitted[s, c], CHUNK) for c in cheats]
            plan += [(f"{c} | trained on it", c, fitted[s, c], CHUNK) for c in cheats]
            if s in lsl_subjects:
                plan += [("chunks of 1", "clean", fitted[s, "clean"], 1),
                         ("uneven chunks", "clean", fitted[s, "clean"], [1, 7, 50, 3, 23, 160])]
            plans.append((task, decoder, s, plan))
        live = dict(pool.map(_stream, plans))
        log(f"streamed {len(tested) + len(cheats)} conditions + checks, {(time.monotonic() - began) / 60:.1f} min")

    offline = {s: decoder.offline(fitted[s, "clean"], tested_on[s]) for s in ids}
    balanced = getattr(task, "balanced", False)
    clean = {s: trial_accuracy(live[s]["clean"], balanced) for s in ids}
    report = {"dataset": task.name, "decoder": decoder.name, "chance": 1 / len(task.classes),
              "metric": "balanced accuracy" if balanced else "accuracy",
              "subjects": len(ids), "folds": len(folds), "skipped": skipped, "not run (channels missing)": missing,
              "trials": sum(len(offline[s]["trials"]) for s in ids)}
    report["offline accuracy"] = {s: trial_accuracy(offline[s], balanced) for s in ids}
    report["clean"] = summarize(clean)

    checks = {
        "live == offline": compare({s: (live[s]["clean"], offline[s]) for s in ids}),
        "chunks of 1 == chunks of 10": compare({s: (live[s]["chunks of 1"], live[s]["clean"])
                                                for s in ids if "chunks of 1" in live[s]}),
        "uneven chunks == chunks of 10": compare({s: (live[s]["uneven chunks"], live[s]["clean"])
                                                  for s in ids if "uneven chunks" in live[s]}),
    }

    report["conditions"] = {}
    for name in tested[1:]:
        scores = {s: trial_accuracy(live[s][name], balanced) for s in ids}
        report["conditions"][name] = {"accuracy": summarize(scores), "gap": paired(scores, clean),
                                      "per subject": scores}
    report["cheating"] = {}
    for name in cheats:
        same = {s: trial_accuracy(live[s][f"{name} | trained on it"], balanced) for s in ids}
        transfer = {s: trial_accuracy(live[s][f"{name} | trained on it, tested clean"], balanced) for s in ids}
        report["cheating"][name] = {"same": summarize(same), "on clean": summarize(transfer),
                                    "dependence": paired(transfer, clean)}

    if getattr(task, "inquiry_gap", None) is not None:
        spelled = {s: spell(live[s]["clean"], meta[s], task, decoder.stop) for s in ids}
        report["letters"] = letter_report(spelled, meta, task)
        checks["live letters == offline letters"] = same_letters(
            {s: (spelled[s], spell(offline[s], meta[s], task, decoder.stop)) for s in ids})
        for name in ("chunks of 1", "uneven chunks"):
            checks[f"{name} letters == chunks of 10"] = same_letters(
                {s: (spell(live[s][name], meta[s], task, decoder.stop), spelled[s]) for s in ids if name in live[s]})

    if decoder.self_paced and task.states is not None:
        runs = {s: window_runs(live[s]["clean"], meta[s], task.rate) for s in ids}
        offline_runs = {s: window_runs(offline[s], meta[s], task.rate) for s in ids}
        report["self-paced"] = self_paced(runs, folds, task.states)
        different = []
        for target, entry in report["self-paced"].items():
            for s in ids:
                k = next(i for i, (_, test) in enumerate(folds) if s in test)
                again = commands(offline_runs[s], entry["thresholds"][k])
                if [(r, t, c) for r, run in enumerate(again) for t, c in run] != entry["commands"][s]:
                    different.append((target, s))
        checks["live commands == offline commands"] = {
            "subjects": len(ids), "commands": sum(len(e["commands"][s]) for e in report["self-paced"].values()
                                                  for s in ids), "different": different}

    lsl = {}
    for speed in speeds:
        decisions, windows, pairs = [], [], {}
        for s in [s for s in lsl_subjects if s in ids]:
            got = stream_lsl(task, decoder, fitted[s, "clean"], s, speed)
            decisions += [d for d in got.decisions if d["prediction"] is not None]
            windows += getattr(got, "windows", [])
            pairs[s] = (decoder.live_outputs(got, task.classes), live[s]["clean"])
        checks[f"real LSL at {speed:g}x == in-process"] = compare(pairs)
        lsl[f"{speed:g}x"] = {"decisions": latency_table(decisions)}
        if windows:
            lsl[f"{speed:g}x"]["windows"] = latency_table(windows)
        log(f"LSL at {speed:g}x done")
    report["latency"] = lsl
    report["checks"] = checks
    report["minutes"] = (time.monotonic() - began) / 60
    return report
