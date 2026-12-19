import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from area2_live import PATH, WIDTH, live, models, prepare, same, score, windows
from neuromirror.kinematics import Chain, RunningNormalizer, SilenceGuard
from neuromirror.network import NetworkFaults
from neuromirror.session import open_session
from neuromirror.session_replay import SessionReplay
from neuromirror.spike_scenarios import (FalseSpikes, MergedUnits, MissedSpikes, RateDrift,
                                         TimingJitter, UnitDropout)
from neuromirror.spikes import bin_counts, incomplete_bins, without_lost

ONSET = 60.0
HALFLIFE = 3000
LOSSES = (0.01, 0.05, 0.2)
BURST = 0.05


def counts_for(spikes, keep, n):
    ticks, units = spikes.merged()
    inside = keep[units]
    remap = np.cumsum(keep) - 1
    return bin_counts(ticks[inside], remap[units[inside]], int(keep.sum()), WIDTH, 0, n * WIDTH)


def informative(wiener, counts, keep):
    n = counts.shape[1]
    weights = wiener.weights[:-1].reshape(wiener.history, n, -1)
    energy = (weights**2).sum(axis=(0, 2)) * counts.var(axis=0)
    return np.flatnonzero(keep)[np.argsort(energy)[::-1]]


def scenarios(order, held_in, seconds):
    rng = np.random.default_rng(0)
    out = {}
    for n in (5, 10, 20):
        out[f"dropout, top {n} units"] = UnitDropout(order[:n], ONSET)
    for fraction in (0.1, 0.3, 0.5):
        out[f"missed spikes {fraction:.0%}"] = MissedSpikes(fraction, seed=1)
    for rate in (2.0, 5.0, 10.0):
        out[f"false spikes {rate:g} Hz"] = FalseSpikes(rate, seconds, seed=1)
    for pairs in (5, 10, 20):
        chosen = rng.permutation(held_in)[: 2 * pairs]
        out[f"merged units, {pairs} pairs"] = MergedUnits(chosen.reshape(pairs, 2))
    for spread in (0.25, 0.5, 1.0):
        out[f"rate drift, sd {spread:g}"] = RateDrift(spread, seconds, seed=1)
    for sd in (0.002, 0.005, 0.02):
        out[f"jitter {sd * 1000:g} ms"] = TimingJitter(sd, seed=1)
    return out


LIVE = ["dropout, top 10 units", "missed spikes 30%", "false spikes 5 Hz", "merged units, 10 pairs",
        "rate drift, sd 0.5", "jitter 5 ms"]


def chains(session, counts, targets):
    train = windows(session.trials, "train")
    pick = lambda x: [x[a:b] for _, a, b in train]
    plain = [m.fit(pick(counts), pick(targets)) for m in models()]
    rows = np.vstack(pick(counts))
    normalizer = RunningNormalizer(rows.mean(axis=0), rows.var(axis=0), HALFLIFE)
    scaled = normalizer.run(counts)
    normed = [m.fit(pick(scaled), pick(targets)) for m in models()]
    guard = SilenceGuard(rows.mean(axis=0))
    out = []
    for p, q in zip(plain, normed):
        out += [Chain(p), Chain(p, guard=guard), Chain(q, normalizer), Chain(q, normalizer, guard)]
    return out, guard


def lossy(session, keep, n, loss):
    probe = SessionReplay(session, events=False)
    network = NetworkFaults(1.0 / probe.period_seconds, probe.n_periods, loss=loss, burst=BURST, packet=1, seed=1)
    ticks, units = session.spikes.merged()
    ticks, units = without_lost(ticks, units, network.lost, probe.first, probe.period)
    inside = keep[units]
    remap = np.cumsum(keep) - 1
    counts = bin_counts(ticks[inside], remap[units[inside]], int(keep.sum()), WIDTH, 0, n * WIDTH)
    return network, counts, ~incomplete_bins(network.lost, probe.first, probe.period, WIDTH, n)


def flagged(guard, counts):
    live = guard.live()
    return float(np.mean([~live.step(row) for row in counts]))


def main(live_speed="10"):
    results = {"bin width ms": WIDTH, "dropout onset s": ONSET, "normalizer halflife bins": HALFLIFE}
    with open_session(PATH) as session:
        keep, counts, targets = prepare(session)
        decoders, guard = chains(session, counts, targets)
        order = informative(decoders[0].model, counts, keep)
        seconds = len(counts) * WIDTH / 1000
        cases = scenarios(order, np.flatnonzero(keep), seconds)
        results["dropout order"] = [session.spikes.units[u] for u in order]
        results["scenarios"] = {name: s.describe() for name, s in cases.items()}
        results["offline"] = {}
        predicted = {}
        for name, scenario in [("clean", None), *cases.items()]:
            started = time.time()
            spikes = session.spikes if scenario is None else scenario.apply(session.spikes)
            broken = counts_for(spikes, keep, len(counts))
            predicted[name] = [d.predict(broken) for d in decoders]
            results["offline"][name] = {
                "spikes": spikes.count, "unit-bins flagged silent": flagged(guard, broken),
                **{d.name: score(session, targets, p) for d, p in zip(decoders, predicted[name])}}
            print(name, f"{time.time() - started:.0f} s",
                  {d.name: round(results["offline"][name][d.name]["mean"], 3) for d in decoders}, flush=True)
        aware = [Chain(d.model, gaps=g) for d in decoders[::4] for g in (False, True)]
        results["network"] = {"burst s": BURST}
        networks = {}
        for loss in LOSSES:
            network, broken, complete = lossy(session, keep, len(counts), loss)
            name = f"packet loss {loss:.0%}"
            networks[name] = network
            predicted[name] = [d.predict(broken, complete) for d in aware]
            results["network"][name] = {
                "periods lost": float(network.lost.mean()), "bins incomplete": float(1 - complete.mean()),
                **{d.name: score(session, targets, p) for d, p in zip(aware, predicted[name])}}
            print(name, {d.name: round(results["network"][name][d.name]["mean"], 3) for d in aware}, flush=True)
        Path("results").mkdir(exist_ok=True)
        Path("results/spike_stress.json").write_text(json.dumps(results, indent=1, default=int))
        results["live"] = {}
        name = "packet loss 5%"
        out, timing = live(session, aware, keep, float(live_speed), name="stress-net", network=networks[name])
        results["live"][name] = {"timing": timing,
                                 **{d.name: same(p, o) for d, p, o in zip(aware, out, predicted[name])}}
        print("live", name, {d.name: results["live"][name][d.name]["identical"] for d in aware}, flush=True)
        for i, name in enumerate(LIVE):
            spikes = cases[name].apply(session.spikes)
            broken = replace(session, spikes=spikes)
            out, timing = live(broken, decoders, keep, float(live_speed), name=f"stress{i}")
            results["live"][name] = {"timing": timing,
                                     **{d.name: same(p, o) for d, p, o in zip(decoders, out, predicted[name])}}
            print("live", name, {d.name: results["live"][name][d.name]["identical"] for d in decoders},
                  "p99", round(timing["bin closed to decoded, ms"]["p99"], 2), flush=True)
            Path("results/spike_stress.json").write_text(json.dumps(results, indent=1, default=int))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
