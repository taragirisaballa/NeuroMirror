import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from neuromirror.benchmark import compare, stream_runs
from neuromirror.datasets import Run, SitStandImagery
from neuromirror.decoders import BandPowerDecoder, RecenteredDecoder

PARTS = {"sit-to-stand": ("1", "2"), "stand-to-sit": ("3", "4")}
OFFLINE_TRIALS = 90
WINDOWS, RUN = 60, 5


def five_in_a_row(p, windows=WINDOWS, run=RUN):
    streak = np.zeros(run)
    streak[0] = 1.0
    done = 0.0
    for _ in range(windows):
        done += streak[-1] * p
        streak = np.concatenate([[streak.sum() * (1 - p)], streak[:-1] * p])
    return float(done)


def rule_chance():
    epochs = WINDOWS // RUN
    return {f"{p:.0%} per window": {"any 5 in a row": five_in_a_row(p),
                                    "5 in one 1 s epoch": float(1 - (1 - p**RUN) ** epochs)}
            for p in (0.5, 0.6, 0.7, 0.8)}


def is_decision(event):
    return event.label in {"101", "102", "103", "104"}


def split(run, codes):
    events = sorted(run.events, key=lambda e: e.onset)
    cues = [e for e in events if e.label in codes]
    offline, online = cues[:OFFLINE_TRIALS], cues[OFFLINE_TRIALS:]
    starts = [e.onset for e in events if e.label == "200"] + [np.inf]
    original = []
    for cue in online:
        end = min(s for s in starts if s > cue.onset)
        decided = [e for e in events if is_decision(e) and cue.onset < e.onset < end]
        original.append((str(int(decided[0].label) - 100), decided[0].onset - cue.onset) if decided else (None, None))
    stray = sum(is_decision(e) for e in events
                if offline[0].onset <= e.onset < online[0].onset and str(int(e.label) - 100) in codes)
    part = lambda kept: Run(run.subject, run.index, run.seed, run.sampling_rate, run.channels, kept, run.data)
    return part(offline), part(online), online, original, stray


def decoders(task):
    setup = {"picks": task.picks, "rate": task.rate, "trial": task.trial}
    return {"band power": BandPowerDecoder(**setup), "re-centered": RecenteredDecoder(**setup)}


def subject_result(subject):
    mne.set_log_level("error")
    task = SitStandImagery()
    with threadpool_limits(1):
        run = task.runs(subject)[0]
        out = {"subject": subject, "original": [], "original seconds": [], "truth": [], "parts": [],
               "decisions during offline trials": 0, "online trials": {}, "ours": {}}
        pieces = {}
        for part, codes in PARTS.items():
            train, test, cues, original, stray = split(run, codes)
            pieces[part] = (train, test)
            out["online trials"][part] = len(cues)
            out["decisions during offline trials"] += stray
            out["truth"] += [task.classes[c.label] for c in cues]
            out["parts"] += [part] * len(cues)
            out["original"] += [None if code is None else task.classes[code] for code, _ in original]
            out["original seconds"] += [t for _, t in original]
        for name, decoder in decoders(task).items():
            mine = {"predictions": [], "labels": [], "live == offline": True, "largest probability difference": 0.0}
            for part, (train, test) in pieces.items():
                fitted = decoder.fit([decoder.prepare([train], task)])
                offline = decoder.offline(fitted, decoder.prepare([test], task))
                live = decoder.live_outputs(stream_runs(decoder.stream(fitted, run.names, task), [test], 10),
                                            task.classes)
                check = compare({subject: (live, offline)})
                mine["predictions"] += [p for _, p in live["trials"]]
                mine["labels"] += [y for y, _ in live["trials"]]
                mine["live == offline"] &= not check["different"]
                mine["largest probability difference"] = max(mine["largest probability difference"],
                                                             check["largest probability difference"])
            out["ours"][name] = mine
    return out


def accuracy(predictions, truth):
    return float(np.mean([0.5 if p is None else float(p == y) for p, y in zip(predictions, truth)]))


def summary(results):
    subjects = [r["subject"] for r in results]
    seconds = [t for r in results for t in r["original seconds"] if t is not None]
    wrong = sum(o is not None and o != y for r in results for o, y in zip(r["original"], r["truth"]))
    report = {"original BCI (descriptive only, its markers log the first correct output)": {
        "online trials": sum(len(r["truth"]) for r in results),
        "correct output within 15 s": float(np.mean([o is not None for r in results for o in r["original"]])),
        "wrong outputs logged": wrong,
        "seconds to correct output, median": float(np.median(seconds)),
        "correct output within 12 s of 0.2 s windows, by per-window accuracy": rule_chance()}}
    for name in results[0]["ours"]:
        scores = {s: accuracy(r["ours"][name]["predictions"], r["truth"]) for s, r in zip(subjects, results)}
        parts = {}
        for part in PARTS:
            parts[part] = float(np.mean([accuracy([p for p, q in zip(r["ours"][name]["predictions"], r["parts"]) if q == part],
                                                  [y for y, q in zip(r["truth"], r["parts"]) if q == part])
                                         for r in results]))
        values = np.array(list(scores.values()))
        half = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
        report[name] = {"online accuracy, trained on offline trials": float(values.mean()),
                        "ci95": [float(values.mean() - half), float(values.mean() + half)],
                        "by movement": parts,
                        "subjects above chance (binomial p < 0.05)": int(sum(
                            binomtest(round(scores[s] * len(r["truth"])), len(r["truth"]), 0.5,
                                      alternative="greater").pvalue < 0.05 for s, r in zip(subjects, results))),
                        "live == offline, every subject": all(r["ours"][name]["live == offline"] for r in results),
                        "largest probability difference": max(r["ours"][name]["largest probability difference"]
                                                              for r in results),
                        "per subject": scores}
    return report


def main(workers=4):
    task = SitStandImagery()
    with ProcessPoolExecutor(int(workers)) as pool:
        results = list(pool.map(subject_result, task.subjects()))
    for r in results:
        labels = r["ours"]["re-centered"]["labels"]
        assert labels == r["truth"], f"subject {r['subject']}: trial order differs"
    report = summary(results)
    print(json.dumps({k: {m: v for m, v in x.items() if m != "per subject"} for k, x in report.items()}, indent=1))
    Path("results").mkdir(exist_ok=True)
    Path("results/online_comparison.json").write_text(json.dumps({"summary": report, "subjects": results}, indent=1))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
