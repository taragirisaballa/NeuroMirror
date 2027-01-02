import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

from neuromirror import electrodes, mc_rtt
from neuromirror.kinematics import WienerFilter, r2

TRAIN = 0.75
SEEDS = range(5)
PAIRS = 400


def decoder(counts, velocity):
    return WienerFilter(history=10, alpha=10.0).fit([counts], [velocity])


def nearest(a, b):
    after = np.searchsorted(b, a)
    gaps = np.minimum(np.abs(a - b[np.maximum(after - 1, 0)]), np.abs(b[np.minimum(after, len(b) - 1)] - a))
    return gaps


def closest_spikes(times, channel, rng):
    same = [(i, j) for i in range(len(times)) for j in range(i) if channel[i] == channel[j]]
    apart = [(i, j) for i in range(len(times)) for j in range(i) if channel[i] != channel[j]]
    apart = [apart[k] for k in rng.choice(len(apart), min(PAIRS, len(apart)), replace=False)]
    out = {"pairs on one electrode": len(same)}
    for name, pairs in (("one electrode", same), ("different electrodes", apart)):
        gaps = [nearest(times[i], times[j]) * 1000 for i, j in pairs]
        out[f"{name}, shortest gap between two neurons ms"] = float(min(g.min() for g in gaps))
        out[f"{name}, share of spikes within 4 ms of the other neuron"] = float(np.mean(np.concatenate(gaps) < 4))
    return out


def mc_rtt_neurons():
    with h5py.File(mc_rtt.PATH, "r") as f:
        units = f["units"]
        times = np.split(units["spike_times"][()], units["spike_times_index"][()][:-1])
        return [np.sort(t) for t in times], units["electrodes"][()]


def real_session(path):
    rec = electrodes.load(path)
    cut, v = int(TRAIN * len(rec.counts)), rec.velocity
    score = lambda x: float(r2(v[cut:], decoder(x[:cut], v[:cut]).predict(x[cut:])))
    return {"session": path.stem, "sorted neurons": int(rec.is_sorted.sum()), "recorder pause ms": electrodes.lockout(rec) * 1000,
            "decoder R2, every crossing": score(rec.crossings()), "decoder R2, sorted neurons": score(rec.counts[:, rec.is_sorted]),
            "share of spikes never sorted": float(rec.counts[:, ~rec.is_sorted].sum() / rec.counts.sum())}


def simulated_against_real():
    rec = electrodes.load()
    cut, v = int(TRAIN * len(rec.counts)), rec.velocity
    out = {}
    for label, memory in (("no memory", ()), ("movement memory", mc_rtt.MEMORY_MS)):
        array = electrodes.fit_array(recording=rec, memory_ms=memory, keep=np.arange(len(v)) < cut)
        features = np.nan_to_num(mc_rtt.design(v, rec.position, array.model.names, mc_rtt.LAG_BINS)[0])
        test = slice(cut, len(v) - mc_rtt.LAG_BINS)
        for readout, real in (("crossings", rec.crossings()[:, array.used]), ("sorted", rec.counts[:, rec.is_sorted])):
            from_real = decoder(real[:cut], v[:cut])
            runs = []
            for seed in SEEDS:
                live = array.read(readout).live(np.random.default_rng(seed))
                fake = np.array([live.step(row) for row in features])
                from_fake = decoder(fake[:cut], v[:cut])
                runs.append([r2(v[test], from_real.predict(fake[test])), r2(v[test], from_fake.predict(fake[test])),
                             r2(v[test], from_fake.predict(real[test])), fake[test].mean() / real[test].mean()])
            names = ("fit on real, tested on simulated", "fit on simulated, tested on simulated",
                     "fit on simulated, tested on real", "simulated spikes per real spike")
            out[f"{readout}, {label}"] = {"fit on real, tested on real": float(r2(v[test], from_real.predict(real[test]))),
                                          **dict(zip(names, np.mean(runs, axis=0).tolist()))}
            print(readout, label, {k: round(x, 3) for k, x in out[f"{readout}, {label}"].items()}, flush=True)
    return out


def main():
    began = time.time()
    rng = np.random.default_rng(0)
    rec = electrodes.load()
    chosen = np.flatnonzero(rec.is_sorted)
    results = {"closest spikes": {"MC_RTT": closest_spikes(*mc_rtt_neurons(), rng),
                                  electrodes.PATH.stem: closest_spikes([rec.times[i] for i in chosen], rec.channel[chosen], rng)}}
    print(json.dumps(results["closest spikes"], indent=1), flush=True)
    results["real sessions"] = []
    for path in sorted(electrodes.PATH.parent.glob("indy_*.mat")):
        results["real sessions"].append(real_session(path))
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in results["real sessions"][-1].items()}, flush=True)
    results["simulated against real"] = simulated_against_real()
    Path("results/electrode_array.json").write_text(json.dumps(results, indent=1))
    print(f"{(time.time() - began) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
