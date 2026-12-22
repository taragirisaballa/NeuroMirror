import numpy as np

from neuromirror.network import NetworkFaults


class Fault:
    name = "clean"
    delay_steps = 0

    def counts(self, step, counts, rng):
        return counts

    def lost(self, step):
        return False


class DeadUnits(Fault):
    def __init__(self, units, onset_step=0, name="dead units"):
        self.units, self.onset_step, self.name = np.asarray(units, dtype=int), onset_step, name

    def counts(self, step, counts, rng):
        if step >= self.onset_step:
            counts = counts.copy()
            counts[self.units] = 0
        return counts


class MissedSpikes(Fault):
    def __init__(self, fraction):
        self.fraction, self.name = fraction, f"{fraction:.0%} missed spikes"

    def counts(self, step, counts, rng):
        return rng.binomial(counts, 1 - self.fraction)


class FalseSpikes(Fault):
    def __init__(self, rate, dt=0.02):
        self.mean, self.name = rate * dt, f"{rate:g} Hz false spikes"

    def counts(self, step, counts, rng):
        return counts + rng.poisson(self.mean, size=counts.shape)


class MergedUnits(Fault):
    def __init__(self, pairs):
        self.pairs, self.name = [(int(a), int(b)) for a, b in pairs], f"{len(pairs)} merged pairs"

    def counts(self, step, counts, rng):
        counts = counts.copy()
        for a, b in self.pairs:
            counts[a] += counts[b]
            counts[b] = 0
        return counts


class RateDrift(Fault):
    def __init__(self, gains, ramp_steps, spread):
        self.log_gains, self.ramp_steps = np.log(gains), ramp_steps
        self.name = f"rate drift, sd {spread:g}"

    def gain(self, step):
        return np.exp(self.log_gains * min(step / self.ramp_steps, 1.0))

    def counts(self, step, counts, rng):
        g = self.gain(step)
        kept = rng.binomial(counts, np.minimum(g, 1.0))
        return kept + rng.poisson(counts * np.maximum(g - 1.0, 0.0))


class PacketLoss(Fault):
    def __init__(self, loss, steps, burst=0.05, dt=0.02, seed=0):
        self.mask = NetworkFaults(1 / dt, steps, loss=loss, burst=burst, packet=1, seed=seed).lost
        self.name = f"{loss:.0%} packet loss"

    def lost(self, step):
        return bool(step < len(self.mask) and self.mask[step])


class AddedDelay(Fault):
    def __init__(self, seconds, dt=0.02):
        self.delay_steps, self.name = int(round(seconds / dt)), f"{seconds * 1000:g} ms added delay"


def drift_gains(n_units, spread, rng):
    return np.exp(rng.normal(0.0, spread, n_units))


def random_pairs(n_units, count, rng):
    units = rng.permutation(n_units)[: 2 * count]
    return list(zip(units[::2], units[1::2]))
