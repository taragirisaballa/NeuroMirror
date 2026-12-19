from dataclasses import replace

import numpy as np


class SpikeScenario:
    kind = "scenario"
    stream = 0

    def __init__(self, seed=0):
        self.seed = seed

    def apply(self, spikes):
        resolution = float(spikes.resolution)
        ticks = [self._unit(np.asarray(t, dtype=np.int64), i, resolution) for i, t in enumerate(spikes.ticks)]
        ticks = self._across(ticks, resolution)
        return replace(spikes, ticks=[np.sort(t) for t in ticks])

    def describe(self):
        return {"kind": self.kind, "seed": self.seed}

    def _rng(self, unit):
        return np.random.default_rng([self.seed, self.stream, unit])

    def _unit(self, ticks, unit, resolution):
        return ticks

    def _across(self, ticks, resolution):
        return ticks


class UnitDropout(SpikeScenario):
    kind = "unit dropout"

    def __init__(self, units, onset):
        super().__init__()
        self.units, self.onset = sorted(int(u) for u in units), onset

    def _unit(self, ticks, unit, resolution):
        if unit in self.units:
            return ticks[ticks < round(self.onset / resolution)]
        return ticks

    def describe(self):
        return {"kind": self.kind, "units": self.units, "onset": self.onset}


class MissedSpikes(SpikeScenario):
    kind = "missed spikes"
    stream = 1

    def __init__(self, fraction, seed=0):
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("fraction must be in [0, 1]")
        super().__init__(seed)
        self.fraction = fraction

    def _unit(self, ticks, unit, resolution):
        return ticks[self._rng(unit).uniform(size=len(ticks)) >= self.fraction]

    def describe(self):
        return {**super().describe(), "fraction": self.fraction}


class FalseSpikes(SpikeScenario):
    kind = "false spikes"
    stream = 2

    def __init__(self, rate, stop, seed=0):
        super().__init__(seed)
        self.rate, self.stop = rate, stop

    def _unit(self, ticks, unit, resolution):
        rng = self._rng(unit)
        last = round(self.stop / resolution)
        extra = rng.integers(0, last, size=rng.poisson(self.rate * self.stop))
        return np.concatenate([ticks, extra])

    def describe(self):
        return {**super().describe(), "rate": self.rate, "stop": self.stop}


class MergedUnits(SpikeScenario):
    kind = "merged units"
    stream = 3

    def __init__(self, pairs):
        super().__init__()
        self.pairs = [(int(a), int(b)) for a, b in pairs]
        used = [u for pair in self.pairs for u in pair]
        if len(used) != len(set(used)):
            raise ValueError("a unit can be in only one merged pair")

    def _across(self, ticks, resolution):
        ticks = list(ticks)
        for keep, absorbed in self.pairs:
            ticks[keep] = np.concatenate([ticks[keep], ticks[absorbed]])
            ticks[absorbed] = ticks[absorbed][:0]
        return ticks

    def describe(self):
        return {"kind": self.kind, "pairs": self.pairs}


class RateDrift(SpikeScenario):
    kind = "rate drift"
    stream = 4

    def __init__(self, spread, stop, smear=0.01, seed=0):
        super().__init__(seed)
        self.spread, self.stop, self.smear = spread, stop, smear

    def gains(self, n_units):
        return np.array([np.exp(self._rng(u).normal(0.0, self.spread)) for u in range(n_units)])

    def _unit(self, ticks, unit, resolution):
        rng = self._rng(unit)
        final = np.exp(rng.normal(0.0, self.spread))
        gain = 1.0 + (final - 1.0) * np.clip(ticks * resolution / self.stop, 0.0, 1.0)
        draw = rng.uniform(size=len(ticks))
        kept = ticks[draw < np.minimum(gain, 1.0)]
        copies = np.repeat(ticks, np.floor(np.maximum(gain - 1.0, 0.0) + draw).astype(np.int64))
        reach = round(self.smear / resolution)
        shifted = copies + rng.integers(-reach, reach + 1, size=len(copies))
        return np.concatenate([kept, shifted[shifted >= 0]])

    def describe(self):
        return {**super().describe(), "spread": self.spread, "stop": self.stop, "smear": self.smear}


class TimingJitter(SpikeScenario):
    kind = "timing jitter"
    stream = 5

    def __init__(self, sd, seed=0):
        super().__init__(seed)
        self.sd = sd

    def _unit(self, ticks, unit, resolution):
        moved = ticks + np.round(self._rng(unit).normal(0.0, self.sd / resolution, size=len(ticks))).astype(np.int64)
        return moved[moved >= 0]

    def describe(self):
        return {**super().describe(), "sd": self.sd}
