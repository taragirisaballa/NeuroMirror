import numpy as np

from .decoders import cue_sample
from .decoding import summarize


def inquiries(events, classes, gap):
    flashes = {}
    for event in events:
        flash = flashes.setdefault(event.onset, {"onset": event.onset, "target": None, "letter": None})
        if event.label in classes:
            flash["target"] = classes[event.label] == 1
        else:
            flash["letter"] = event.label
    flashes = sorted((f for f in flashes.values() if f["target"] is not None and f["letter"] is not None),
                     key=lambda f: f["onset"])
    out = []
    for flash in flashes:
        if not out or flash["onset"] - out[-1][-1]["onset"] > gap:
            out.append([])
        out[-1].append(flash)
    return [{"flashes": group, "target": next((f["letter"] for f in group if f["target"]), None)}
            for group in out]


def evidence(proba):
    p = np.clip(np.asarray(proba, dtype=float), 1e-300, 1.0)
    return float(np.log(p[1]) - np.log(p[0]))


def choices(flashes, scores):
    candidates = sorted({f["letter"] for f in flashes})
    totals = np.zeros(len(candidates))
    out = []
    for flash, score in zip(flashes, scores):
        totals[candidates.index(flash["letter"])] += score
        out.append(candidates[int(np.argmax(totals))])
    return out


def spell(outputs, meta, task, stop):
    found = {(run, int(sample)): proba for run, sample, proba in outputs["windows"]}
    out = []
    for run, info in enumerate(meta):
        for inquiry in inquiries(info["events"], task.classes, task.inquiry_gap):
            if inquiry["target"] is None:
                continue
            flashes = inquiry["flashes"]
            keys = [(run, cue_sample(f["onset"], task.rate) + stop) for f in flashes]
            scores = [evidence(found[k]) if k in found else 0.0 for k in keys]
            out.append({"run": run, "target": inquiry["target"], "candidates": len({f["letter"] for f in flashes}),
                        "choices": choices(flashes, scores)})
    return out


def timing(meta, task):
    spacing, periods, sizes = [], [], []
    for info in meta:
        found = inquiries(info["events"], task.classes, task.inquiry_gap)
        starts = [q["flashes"][0]["onset"] for q in found]
        periods += np.diff(starts).tolist()
        sizes += [len(q["flashes"]) for q in found]
        spacing += [d for q in found for d in np.diff([f["onset"] for f in q["flashes"]])]
    return float(np.median(spacing)), float(np.median(periods)), int(np.median(sizes))


def wolpaw(accuracy, n):
    if accuracy <= 1 / n:
        return 0.0
    bits = np.log2(n) + accuracy * np.log2(accuracy)
    if accuracy < 1:
        bits += (1 - accuracy) * np.log2((1 - accuracy) / (n - 1))
    return float(bits)


def letter_accuracy(spelled, k):
    return float(np.mean([s["choices"][min(k, len(s["choices"])) - 1] == s["target"] for s in spelled]))


def letter_report(spelled, meta, task):
    ids = sorted(spelled)
    sizes = {s: timing(meta[s], task) for s in ids}
    longest = max(size for _, _, size in sizes.values())
    n = float(np.mean([q["candidates"] for s in ids for q in spelled[s]]))
    curve = {}
    for k in range(1, longest + 1):
        scores = {s: letter_accuracy(spelled[s], k) for s in ids}
        seconds = {s: period - (size - min(k, size)) * soa for s, (soa, period, size) in sizes.items()}
        itr = {s: wolpaw(scores[s], n) * 60 / seconds[s] for s in ids}
        curve[k] = {"accuracy": summarize(scores), "seconds per letter": float(np.mean(list(seconds.values()))),
                    "itr": summarize(itr), "per subject": scores}
    return {"inquiries": sum(len(spelled[s]) for s in ids), "candidates": n, "chance": 1 / n,
            "repetitions": longest / n,
            "flash spacing": float(np.mean([v[0] for v in sizes.values()])), "curve": curve}


def same_letters(pairs):
    different = [s for s, (a, b) in pairs.items() if [q["choices"] for q in a] != [q["choices"] for q in b]]
    return {"subjects": len(pairs), "different": different,
            "letters": sum(len(q["choices"]) for a, _ in pairs.values() for q in a)}
