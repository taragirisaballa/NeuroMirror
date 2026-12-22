import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from closed_loop import (DT, SEEDS, SESSION_S, START, calibrated, encoder_model, sequence, summary,  # noqa: E402
                         user_params)

from neuromirror.closed_loop import ClosedLoop  # noqa: E402
from neuromirror.kinematics import Chain, RunningNormalizer, SilenceGuard, WienerFilter, r2  # noqa: E402
from neuromirror.live_decoder import HALFLIFE  # noqa: E402
from neuromirror.loop_faults import (AddedDelay, DeadUnits, FalseSpikes, Fault, MergedUnits, MissedSpikes,  # noqa: E402
                                     PacketLoss, RateDrift, drift_gains, random_pairs)
from neuromirror.tasks import GridTask  # noqa: E402
from neuromirror.user import SimulatedUser  # noqa: E402

N = 4
STEPS = int(SESSION_S / DT)


def decoders(cal):
    counts, intended = cal["counts"], cal["intended"]
    plain = Chain(WienerFilter(history=10, alpha=10.0).fit([counts], [intended]))
    normalizer = RunningNormalizer(counts.mean(axis=0), counts.var(axis=0), HALFLIFE)
    fitted = WienerFilter(history=10, alpha=10.0).fit([normalizer.run(counts)], [intended])
    hardened = Chain(fitted, normalizer, SilenceGuard(counts.mean(axis=0)), gaps=True)
    return {"plain": plain, "hardened": hardened}


def ranked_units(model, counts):
    n = counts.shape[1]
    energy = (model.weights[:-1].reshape(model.history, n, -1) ** 2).sum(axis=(0, 2)) * counts.var(axis=0)
    return np.argsort(energy)[::-1]


def faults(order, n_units, seed):
    rng = np.random.default_rng([seed, 7])
    return [Fault(), DeadUnits(order[:10], name="top 10 units die"),
            DeadUnits(rng.permutation(n_units)[: round(0.2 * n_units)], name="20% of units die"),
            MissedSpikes(0.3), FalseSpikes(5.0), MergedUnits(random_pairs(n_units, 10, rng)),
            RateDrift(drift_gains(n_units, 0.5, rng), STEPS, 0.5), PacketLoss(0.1, STEPS, seed=seed),
            AddedDelay(0.1)]


def offline(chain, fault, held, seed):
    rng = np.random.default_rng([seed, 8])
    counts = np.array([fault.counts(t, c, rng) for t, c in enumerate(held["counts"])])
    lost = np.array([fault.lost(t) for t in range(len(counts))])
    counts[lost] = 0
    predicted = chain.predict(counts, complete=~lost)
    k = fault.delay_steps
    if k:
        predicted = np.vstack([np.zeros((k, 2)), predicted[:-k]])
    return float(r2(held["intended"], predicted))


def closed(chain, fault, encoder, seed):
    rng = np.random.default_rng(300 + seed)
    loop = ClosedLoop(SimulatedUser(dt=DT, rng=rng, **user_params()), encoder.live(rng),
                      GridTask(sequence(300 + seed, N), n=N, spacing=0.12 / N, dt=DT), START,
                      decoder=chain.live(), fault=fault, fault_rng=np.random.default_rng([seed, 9]))
    loop.run(STEPS)
    return summary(loop.task)


def main():
    encoder = encoder_model()
    rows = {}
    for seed in SEEDS:
        cal, held = calibrated(encoder, seed, N)
        chains = decoders(cal)
        order = ranked_units(chains["plain"].model, cal["counts"])
        for fault in faults(order, cal["counts"].shape[1], seed):
            for name, chain in chains.items():
                score = closed(chain, fault, encoder, seed)
                rows.setdefault(fault.name, {}).setdefault(name, []).append(
                    {"offline R2": offline(chain, fault, held, seed), **score})
            print(seed, fault.name, {n: round(r[-1]["bits per second"], 2) for n, r in rows[fault.name].items()},
                  flush=True)
    results = {"grid": f"{N}x{N}", "session s": SESSION_S, "seeds": list(SEEDS), "faults": {}}
    for fault, by in rows.items():
        results["faults"][fault] = {}
        for name, rs in by.items():
            results["faults"][fault][name] = {
                "offline R2": float(np.mean([r["offline R2"] for r in rs])),
                "bits per second": float(np.mean([r["bits per second"] for r in rs])),
                "bits per second by seed": [float(r["bits per second"]) for r in rs],
                **{k: float(np.mean([r[k] for r in rs])) for k in ("correct", "wrong", "timed out")}}
    print(f"{'fault':24s} {'offline plain':>14s} {'hardened':>9s} {'bits/s plain':>13s} {'hardened':>9s}")
    for fault, by in results["faults"].items():
        p, h = by["plain"], by["hardened"]
        print(f"{fault:24s} {p['offline R2']:14.3f} {h['offline R2']:9.3f} {p['bits per second']:13.2f} "
              f"{h['bits per second']:9.2f}   plain by seed {[round(x, 2) for x in p['bits per second by seed']]}"
              f"  hardened {[round(x, 2) for x in h['bits per second by seed']]}")
    Path("results").mkdir(exist_ok=True)
    Path("results/loop_faults.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
