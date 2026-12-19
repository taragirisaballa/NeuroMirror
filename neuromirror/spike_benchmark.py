import threading
import time
from dataclasses import replace

import numpy as np

from .kinematics import Chain, KalmanFilter, RunningNormalizer, SilenceGuard, WienerFilter
from .network import NetworkFaults
from .session import open_session
from .session_replay import WATERMARK, SessionReplay
from .spike_scenarios import FalseSpikes, MergedUnits, MissedSpikes, RateDrift, TimingJitter, UnitDropout
from .spikes import LiveBinner, bin_counts, decode_live, incomplete_bins, without_lost

ONSET = 60.0
HALFLIFE = 3000
BURST = 0.05
BOOTSTRAP = 2000


class SpikeTask:
    def __init__(self, path, name, target="hand_vel", scale=100.0, width=20, align=(-100, 500),
                 onset="move_onset_time", split=("split", "train", "val"), groups=("ctr_hold_bump", "active", "passive"),
                 held_out="heldout"):
        self.path, self.name, self.target, self.scale = path, name, target, scale
        self.width, self.align, self.onset, self.split, self.groups = width, align, onset, split, groups
        self.held_out = held_out

    def load(self, session):
        columns = session.spikes.columns
        self.keep = ~np.asarray(columns[self.held_out], dtype=bool) if self.held_out in columns \
            else np.ones(len(session.spikes.units), dtype=bool)
        signal = session.signals[self.target]
        if signal.rate is None or signal.rate % 1000:
            raise ValueError(f"{self.target} must be sampled at a whole number of samples per ms")
        per_ms = int(signal.rate // 1000)
        values = signal.read() * self.scale
        values = values[: len(values) // per_ms * per_ms].reshape(-1, per_ms, values.shape[1]).mean(axis=1)
        self.n_bins = len(values) // self.width
        self.targets = values[: self.n_bins * self.width].reshape(self.n_bins, self.width, -1).mean(axis=1)
        if float(session.spikes.resolution) * 1000 != 1:
            raise ValueError("spike ticks must be 1 ms for this task")
        trials = session.trials
        column, train, test = self.split
        self.train = self._windows(trials, trials[column] == train)
        self.test = self._windows(trials, trials[column] == test)
        flag, *labels = self.groups
        self.labels = labels
        self.test_groups = np.array([bool(trials[flag][i]) for i, _, _ in self.test])
        self.seconds = self.n_bins * self.width / 1000
        return self

    def _windows(self, trials, chosen):
        out = []
        for i in np.flatnonzero(chosen & np.isfinite(trials[self.onset])):
            at = int(round(trials[self.onset][i] * 1000))
            out.append((i, (at + self.align[0]) // self.width, (at + self.align[1]) // self.width))
        return out

    def counts(self, spikes):
        ticks, units = spikes.merged()
        return self.bin(ticks, units)

    def bin(self, ticks, units):
        inside = self.keep[units]
        remap = np.cumsum(self.keep) - 1
        return bin_counts(ticks[inside], remap[units[inside]], int(self.keep.sum()), self.width, 0,
                          self.n_bins * self.width)


class SpikeDecoder:
    def __init__(self, name, model, hardened=False):
        self.name, self.model, self.hardened = name, model, hardened

    def fit(self, task, counts):
        pick = lambda x: [x[a:b] for _, a, b in task.train]
        rows = np.vstack(pick(counts))
        if not self.hardened:
            return Chain(self.model().fit(pick(counts), pick(task.targets)))
        normalizer = RunningNormalizer(rows.mean(axis=0), rows.var(axis=0), HALFLIFE)
        model = self.model().fit(pick(normalizer.run(counts)), pick(task.targets))
        return Chain(model, normalizer, SilenceGuard(rows.mean(axis=0)), gaps=True)


def default_decoders():
    wiener = lambda: WienerFilter(history=10, alpha=10.0)
    return [SpikeDecoder("Wiener filter", wiener), SpikeDecoder("Wiener filter, hardened", wiener, True),
            SpikeDecoder("Kalman filter", KalmanFilter), SpikeDecoder("Kalman filter, hardened", KalmanFilter, True)]


def informative(task, counts):
    model = WienerFilter(history=10, alpha=10.0).fit([counts[a:b] for _, a, b in task.train],
                                                    [task.targets[a:b] for _, a, b in task.train])
    n = counts.shape[1]
    energy = (model.weights[:-1].reshape(model.history, n, -1) ** 2).sum(axis=(0, 2)) * counts.var(axis=0)
    return np.flatnonzero(task.keep)[np.argsort(energy)[::-1]]


def conditions(task, order):
    rng = np.random.default_rng(0)
    out = {}
    for n in (5, 10, 20):
        out[f"top {n} units die at {ONSET:g} s"] = UnitDropout(order[:n], ONSET)
    for fraction in (0.1, 0.3, 0.5):
        out[f"{fraction:.0%} of spikes missed"] = MissedSpikes(fraction, seed=1)
    for rate in (2.0, 5.0, 10.0):
        out[f"false spikes {rate:g} Hz"] = FalseSpikes(rate, task.seconds, seed=1)
    for pairs in (5, 10, 20):
        out[f"{pairs} merged unit pairs"] = MergedUnits(rng.permutation(np.flatnonzero(task.keep))[: 2 * pairs]
                                                        .reshape(pairs, 2))
    for spread in (0.25, 0.5, 1.0):
        out[f"rate drift, sd {spread:g}"] = RateDrift(spread, task.seconds, seed=1)
    for sd in (0.002, 0.005, 0.02):
        out[f"jitter {sd * 1000:g} ms"] = TimingJitter(sd, seed=1)
    for loss in (0.01, 0.05, 0.2):
        out[f"packet loss {loss:.0%}, {BURST * 1000:g} ms bursts"] = loss
    return out


def packet_loss(session, loss):
    probe = SessionReplay(session, events=False)
    return probe, NetworkFaults(1.0 / probe.period_seconds, probe.n_periods, loss=loss, burst=BURST, packet=1, seed=1)


def corrupted(task, session, condition):
    if isinstance(condition, float):
        probe, network = packet_loss(session, condition)
        ticks, units = without_lost(*session.spikes.merged(), network.lost, probe.first, probe.period)
        return task.bin(ticks, units), ~incomplete_bins(network.lost, probe.first, probe.period, task.width,
                                                        task.n_bins)
    return task.counts(condition.apply(session.spikes)), None


def trial_stats(task, predicted):
    stats = []
    for _, a, b in task.test:
        truth, guess = task.targets[a:b], predicted[a:b]
        stats.append(np.concatenate([((truth - guess) ** 2).sum(axis=0), truth.sum(axis=0), (truth**2).sum(axis=0),
                                     [len(truth)]]))
    return np.array(stats)


def r2_from(stats, weights):
    d = (stats.shape[1] - 1) // 3
    s = weights @ stats
    n = s[..., -1:]
    total = s[..., 2 * d : 3 * d] - s[..., d : 2 * d] ** 2 / n
    return (1 - s[..., :d] / total).mean(axis=-1)


def score(task, stats, weights):
    groups = [task.test_groups == flag for flag in (False, True)]
    return np.mean([r2_from(stats[g], weights[..., g]) for g in groups], axis=0)


def resamples(task, n=BOOTSTRAP, seed=0):
    rng = np.random.default_rng(seed)
    weights = np.zeros((n, len(task.test)))
    for flag in (False, True):
        members = np.flatnonzero(task.test_groups == flag)
        picks = rng.choice(members, size=(n, len(members)))
        for b in range(n):
            np.add.at(weights[b], picks[b], 1.0)
    return weights


def summary(point, draws):
    return {"mean": float(point), "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}


def stream_rows(ticks, units, first, last, period):
    rows, at = [], 0
    edges = np.arange(first, last, period)
    stops = np.searchsorted(ticks, np.minimum(edges + period, last))
    for lo, stop in zip(edges, stops):
        rows.append(np.column_stack([units[at:stop], ticks[at:stop]]))
        rows.append([[WATERMARK, min(lo + period, last)]])
        at = stop
    return np.vstack(rows).astype(float)


def binned_in_periods(task, session, period):
    ticks, units = session.spikes.merged()
    inside = task.keep[units]
    remap = np.cumsum(task.keep) - 1
    ticks, units = ticks[inside], remap[units[inside]]
    binner = LiveBinner(int(task.keep.sum()), task.width, 0, period)
    return binner.push(stream_rows(ticks, units, 0, task.n_bins * task.width, period))


def live_run(session, task, chains, speed, name, stop=None, network=None):
    replay = SessionReplay(session, speed=speed, stop=stop, name=name, events=False, network=network)
    result = {}
    receiver = threading.Thread(target=lambda: result.update(
        out=decode_live(name, chains, task.keep, task.width, timeout=60)))
    receiver.start()
    replay.run(wait_for_receiver=60)
    receiver.join()
    if replay.error is not None:
        raise replay.error
    predictions, timing, binner = result["out"]
    return predictions, timing, binner


def compare(live, offline):
    n = min(len(live), len(offline))
    different = int(np.sum(np.any(live[:n] != offline[:n], axis=1)))
    return {"bins": n, "different": different,
            "largest difference": float(np.max(np.abs(live[:n] - offline[:n]))) if n else None}


def latency(timing):
    out = {}
    for label, values in (("transport", timing[:, 1] - timing[:, 0]), ("binning and decoding", timing[:, 2] - timing[:, 1]),
                          ("bin closed to decoded", timing[:, 2] - timing[:, 0])):
        values = values[np.isfinite(values)] * 1000
        out[label] = {"p50": float(np.median(values)), "p99": float(np.percentile(values, 99)),
                      "max": float(np.max(values))}
    return out


def run_spike_benchmark(task, decoders=None, speed=10.0, latency_seconds=300.0, log=print):
    decoders = decoders or default_decoders()
    began = time.monotonic()
    with open_session(task.path) as session:
        task.load(session)
        counts = task.counts(session.spikes)
        chains = [d.fit(task, counts) for d in decoders]
        order = informative(task, counts)
        weights = resamples(task)
        offline = [c.predict(counts) for c in chains]
        clean_stats = [trial_stats(task, p) for p in offline]
        reports = {}
        for d, stats in zip(decoders, clean_stats):
            reports[d.name] = {
                "dataset": task.name, "decoder": d.name, "metric": "velocity R2, mean of active and passive trials",
                "bins": task.n_bins, "bin width ms": task.width, "units": int(task.keep.sum()),
                "test trials": len(task.test), "train trials": len(task.train),
                "clean": summary(score(task, stats, np.ones(len(task.test))), score(task, stats, weights)),
                "groups": {label: float(r2_from(stats[task.test_groups == flag], np.ones(np.sum(task.test_groups == flag))))
                           for label, flag in zip(task.labels, (False, True))},
                "conditions": {}, "checks": {}, "latency": {}}
        log(f"clean: " + ", ".join(f"{d.name} {reports[d.name]['clean']['mean']:.3f}" for d in decoders))
        tested = conditions(task, order)
        for name, condition in tested.items():
            broken, complete = corrupted(task, session, condition)
            for d, chain, stats in zip(decoders, chains, clean_stats):
                got = trial_stats(task, chain.predict(broken, complete))
                point = score(task, got, np.ones(len(task.test)))
                draws = score(task, got, weights)
                clean_point = reports[d.name]["clean"]["mean"]
                reports[d.name]["conditions"][name] = {
                    "score": summary(point, draws),
                    "gap": summary(point - clean_point, draws - score(task, stats, weights))}
            log(f"{name}: " + ", ".join(f"{reports[d.name]['conditions'][name]['score']['mean']:.3f}" for d in decoders))

        for period in (1, 50):
            rows = binned_in_periods(task, session, period)
            for d, chain, out in zip(decoders, chains, offline):
                reports[d.name]["checks"][f"{period} ms packets == offline"] = compare(chain.predict(rows), out)
        log("packet size checks done")

        predictions, timing, binner = live_run(session, task, chains, speed, f"bench-{speed:g}x")
        for d, live, out in zip(decoders, predictions, offline):
            reports[d.name]["checks"][f"real LSL at {speed:g}x == offline"] = compare(live, out)
        log(f"LSL at {speed:g}x done, late spikes {binner.late}")

        probe, network = packet_loss(session, 0.05)
        broken, complete = corrupted(task, session, 0.05)
        predictions, timing, binner = live_run(session, task, chains, speed, f"bench-loss-{speed:g}x", network=network)
        same_marks = bool(np.array_equal(binner.complete, complete[: len(binner.complete)]))
        for d, chain, live in zip(decoders, chains, predictions):
            check = compare(live, chain.predict(broken, complete))
            check["incomplete bins found"] = binner.complete.count(False)
            check["same bins marked as offline"] = same_marks
            reports[d.name]["checks"][f"real LSL at {speed:g}x with 5% packet loss == offline"] = check
        log("LSL with packet loss done")

        predictions, timing, binner = live_run(session, task, chains, 1.0, "bench-1x", stop=latency_seconds)
        for d, live, out in zip(decoders, predictions, offline):
            reports[d.name]["checks"]["real LSL at 1x == offline"] = compare(live, out)
            reports[d.name]["latency"]["1x"] = latency(timing)
            reports[d.name]["latency"]["late spikes"] = int(binner.late)
        log("LSL at 1x done")
    for report in reports.values():
        report["minutes"] = (time.monotonic() - began) / 60
    return reports
