import json
import sys
import threading
from pathlib import Path

import numpy as np

from neuromirror.kinematics import KalmanFilter, WienerFilter, r2
from neuromirror.session import open_session
from neuromirror.session_replay import SessionReplay
from neuromirror.spikes import bin_counts, decode_live

PATH = Path("data/raw/dandi/000127/sub-Han_desc-train_behavior+ecephys.nwb")
WIDTH = 20
ALIGN = (-100, 500)
LAGS = (0, 20, 40, 60, 100)


def prepare(session, width=WIDTH, lag=0):
    keep = ~session.spikes.columns["heldout"]
    ticks, units = session.spikes.merged()
    inside = keep[units]
    remap = np.cumsum(keep) - 1
    velocity = session.signals["hand_vel"].read() * 100
    n = len(velocity) // width
    counts = bin_counts(ticks[inside], remap[units[inside]], int(keep.sum()), width, 0, n * width)
    if lag:
        velocity = np.vstack([np.full((lag, 2), np.nan), velocity[:-lag]])
    targets = velocity[: n * width].reshape(n, width, 2).mean(axis=1)
    return keep, counts, targets


def windows(trials, split, width=WIDTH):
    out = []
    for i in np.flatnonzero((trials["split"] == split) & np.isfinite(trials["move_onset_time"])):
        onset = int(round(trials["move_onset_time"][i] * 1000))
        out.append((i, (onset + ALIGN[0]) // width, (onset + ALIGN[1]) // width))
    return out


def models():
    return [WienerFilter(history=10, alpha=10.0), KalmanFilter()]


def fit(session, counts, targets):
    train = windows(session.trials, "train")
    return [m.fit([counts[a:b] for _, a, b in train], [targets[a:b] for _, a, b in train]) for m in models()]


def score(session, targets, predicted):
    val = windows(session.trials, "val")
    bumped = session.trials["ctr_hold_bump"]
    out = {}
    for label, flag in (("active", False), ("passive", True)):
        chosen = [(a, b) for i, a, b in val if bumped[i] == flag]
        out[label] = r2(np.vstack([targets[a:b] for a, b in chosen]),
                        np.vstack([predicted[a:b] for a, b in chosen]))
    out["mean"] = (out["active"] + out["passive"]) / 2
    return out


def live(session, fitted, keep, speed, stop=None, name="area2", network=None):
    replay = SessionReplay(session, speed=speed, stop=stop, name=f"{name}-{speed:g}", events=False,
                           network=network)
    result = {}

    def receive():
        result["out"] = decode_live(f"{name}-{speed:g}", fitted, keep, WIDTH, timeout=30)

    receiver = threading.Thread(target=receive)
    receiver.start()
    replay.run(wait_for_receiver=60)
    receiver.join()
    predictions, timing, binner = result["out"]
    latency = (timing[:, 2] - timing[:, 0]) * 1000
    waiting = (timing[:, 1] - timing[:, 0]) * 1000
    work = (timing[:, 2] - timing[:, 1]) * 1000
    lateness = (replay.log[:, 3] - replay.log[:, 2]) * 1000
    summary = lambda x: {"median": float(np.nanmedian(x)), "p99": float(np.nanpercentile(x, 99)),
                         "max": float(np.nanmax(x))}
    return predictions, {"bins": len(timing), "late spikes": int(binner.late), "gaps": len(binner.gaps),
                         "incomplete bins": binner.complete.count(False),
                         "bin closed to decoded, ms": summary(latency),
                         "transport, ms": summary(waiting), "binning + decoders, ms": summary(work),
                         "sender lateness, ms": summary(lateness)}


def same(live_predictions, offline):
    n = len(live_predictions)
    return {"bins compared": n, "identical": bool(np.array_equal(live_predictions, offline[:n])),
            "largest difference": float(np.max(np.abs(live_predictions - offline[:n]))) if n else None}


def main(speed_check="10", latency_seconds="300"):
    results = {"bin width ms": WIDTH, "align ms": ALIGN}
    with open_session(PATH) as session:
        keep, counts, targets = prepare(session)
        fitted = fit(session, counts, targets)
        offline = [m.predict(counts) for m in fitted]
        results["offline"] = {m.name: score(session, targets, p) for m, p in zip(fitted, offline)}
        print("offline", json.dumps(results["offline"], indent=1), flush=True)
        results["lag sweep"] = {}
        for lag in LAGS:
            _, c, t = prepare(session, lag=lag)
            results["lag sweep"][lag] = {m.name: score(session, t, m.predict(c))["mean"] for m in fit(session, c, t)}
        print("lag sweep", results["lag sweep"], flush=True)
        for speed, stop in ((float(speed_check), None), (1.0, float(latency_seconds))):
            predictions, timing = live(session, fitted, keep, speed, stop)
            results[f"live at {speed:g}x"] = {
                "timing": timing, **{m.name: same(p, o) for m, p, o in zip(fitted, predictions, offline)}}
            print(f"live at {speed:g}x", json.dumps(results[f"live at {speed:g}x"], indent=1), flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/area2_live.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
