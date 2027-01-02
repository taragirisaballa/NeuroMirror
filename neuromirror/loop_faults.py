from dataclasses import dataclass
from typing import Callable

import numpy as np

from neuromirror.network import NetworkFaults

DT = 0.02
DRIFT_RAMP_S = 60
SLOW_RAMP_S = 120
SPIKE_SHRINK, REPLACED, LOUDNESS, SETTLING_MONTHS = 0.03, 0.3, 0.9, 0.17
REST = (0.0, 0.0)


def aged(months):
    settled = 1 - np.exp(-months / SETTLING_MONTHS)
    return {"shrink": float(np.exp(-SPIKE_SHRINK * months)), "replaced": REPLACED * settled,
            "loudness": LOUDNESS * np.sqrt(settled)}


class Fault:
    name = "clean"
    delay_steps = 0

    def counts(self, step, counts, rng):
        return counts

    def lost(self, step):
        return False

    def turn(self, step):
        return None

    def array(self, step):
        return {}

    def user(self, step):
        return REST

    def motion(self, step, velocity):
        return velocity

    def take_over(self, old):
        pass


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
        return np.exp(self.log_gains * np.clip(step / self.ramp_steps, 0.0, 1.0))

    def counts(self, step, counts, rng):
        g = self.gain(step)
        kept = rng.binomial(counts, np.minimum(g, 1.0))
        return kept + rng.poisson(counts * np.maximum(g - 1.0, 0.0))


class PacketLoss(Fault):
    def __init__(self, loss, steps, burst=0.05, dt=0.02, seed=0):
        self.mask = NetworkFaults(1 / dt, steps, loss=loss, burst=burst, packet=1, seed=seed).lost
        self.name = f"{loss:.0%} packet loss"

    def lost(self, step):
        return bool(0 <= step < len(self.mask) and self.mask[step])


class AddedDelay(Fault):
    def __init__(self, seconds, dt=0.02):
        self.delay_steps, self.name = int(round(seconds / dt)), f"{seconds * 1000:g} ms added delay"


class TwoState:
    def __init__(self, fraction, mean_steps, seed, block=180000):
        self.leave = min(1.0, 1.0 / mean_steps)
        self.enter = fraction * self.leave / (1 - fraction)
        if self.enter > 1:
            self.enter, self.leave = 1.0, (1 - fraction) / fraction
        rng = np.random.default_rng([seed, 100])
        self.state = bool(rng.uniform() < fraction)
        self.draws = rng.uniform(size=block)
        self.at = 0

    def __call__(self, step):
        if step < 0:
            return False
        if step < self.at:
            raise ValueError(f"already past step {step}")
        while self.at < step:
            draw = self.draws[self.at % len(self.draws)]
            self.state = bool(draw >= self.leave if self.state else draw < self.enter)
            self.at += 1
        return self.state


class LinkLoss(Fault):
    def __init__(self, loss, burst=0.05, seed=0, dt=DT):
        self.down = TwoState(loss, burst / dt, seed)

    def lost(self, step):
        return self.down(step)


class SlowLoss(Fault):
    def __init__(self, order, share, ramp_steps):
        self.order, self.share, self.ramp_steps = np.asarray(order, dtype=int), share, ramp_steps

    def dead(self, step):
        level = np.clip(step / self.ramp_steps, 0.0, 1.0)
        return self.order[: int(self.share * len(self.order) * level + 1e-9)]

    def counts(self, step, counts, rng):
        counts = counts.copy()
        counts[self.dead(step)] = 0
        return counts


class TuningDrift(Fault):
    def __init__(self, angles, ramp_steps):
        self.angles, self.ramp_steps = np.asarray(angles, dtype=float), ramp_steps

    def turn(self, step):
        level = float(np.clip(step / self.ramp_steps, 0.0, 1.0))
        return self.angles * level if level else None


class ShuffledUnits(Fault):
    def __init__(self, units):
        self.units = np.asarray(units, dtype=int)

    def counts(self, step, counts, rng):
        counts = counts.copy()
        counts[self.units] = counts[np.roll(self.units, 1)]
        return counts


class NoiseBursts(Fault):
    def __init__(self, per_minute, rate=100.0, length=0.2, seed=0, dt=DT):
        gap = 60.0 / per_minute if per_minute else np.inf
        self.on = TwoState(length / (length + gap), length / dt, seed)
        self.mean = rate * dt

    def counts(self, step, counts, rng):
        return counts + rng.poisson(self.mean, size=counts.shape) if self.on(step) else counts


class StuckUnits(Fault):
    def __init__(self, units, ceiling):
        self.units, self.ceiling = np.asarray(units, dtype=int), np.asarray(ceiling)

    def counts(self, step, counts, rng):
        counts = counts.copy()
        counts[self.units] = self.ceiling[self.units]
        return counts


class SpikeJitter(Fault):
    def __init__(self, seconds, dt=DT):
        self.bins = seconds / dt
        self.waiting = {}

    def take_over(self, old):
        self.waiting = old.waiting

    def counts(self, step, counts, rng):
        unit = np.repeat(np.arange(len(counts)), counts)
        late = np.floor(rng.uniform(size=len(unit)) + np.abs(rng.standard_normal(len(unit))) * self.bins).astype(int)
        for k in np.unique(late):
            arriving = np.bincount(unit[late == k], minlength=len(counts))
            self.waiting[step + k] = self.waiting.get(step + k, 0) + arriving
        out = self.waiting.pop(step, None)
        return np.zeros_like(counts) if out is None else out.astype(counts.dtype)


class Tired(Fault):
    def __init__(self, share, ramp_steps):
        self.share, self.ramp_steps = share, ramp_steps

    def user(self, step):
        return float(self.share * np.clip(step / self.ramp_steps, 0.0, 1.0)), 0.0


class Distracted(Fault):
    def __init__(self, share):
        self.share = share

    def user(self, step):
        return 0.0, self.share


class CursorChange(Fault):
    def __init__(self, gain=1.0, degrees=0.0):
        a = np.radians(degrees)
        self.matrix = gain * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    def motion(self, step, velocity):
        return self.matrix @ velocity


def drift_gains(n_units, spread, rng):
    return np.exp(rng.normal(0.0, spread, n_units))


def random_pairs(n_units, count, rng):
    units = rng.permutation(n_units)[: 2 * count]
    return list(zip(units[::2], units[1::2]))


def ranked_units(model, counts):
    n = counts.shape[1]
    energy = (model.weights[:-1].reshape(model.history, n, -1) ** 2).sum(axis=(0, 2)) * counts.var(axis=0)
    return np.argsort(energy)[::-1]


class ImplantAge(Fault):
    def __init__(self, sources, rng, shrink, replaced, loudness):
        louder, order, others = rng.standard_normal(sources), rng.random(sources), rng.permutation(sources)
        self.state = {"shrink": shrink, "loudness": np.exp(loudness * louder - loudness**2 / 2),
                      "heard": np.where(order < replaced, others, np.arange(sources))}

    def array(self, step):
        return self.state


class SortingMistakes(Fault):
    def __init__(self, share):
        self.share = share

    def array(self, step):
        return {"mistakes": self.share}


class FaultSet(Fault):
    name = "fault set"

    def __init__(self):
        self.active, self.strengths = {}, {}

    @property
    def delay_steps(self):
        return sum(fault.delay_steps for fault, _ in self.active.values())

    def add(self, key, fault, start, strength=None):
        if key in self.active:
            fault.take_over(self.active[key][0])
        self.active[key], self.strengths[key] = (fault, start), strength

    def remove(self, key):
        del self.active[key], self.strengths[key]

    def switch(self, command, source, seed, step):
        key, known = command["id"], command["id"] in self.active
        if not command["on"]:
            if known:
                self.remove(key)
            return known
        spec = FAULTS[key]
        strength = command.get("strength", self.strengths[key] if known else spec.default)
        if known and strength == self.strengths[key]:
            return False
        start = self.active[key][1] if known else step
        rng = np.random.default_rng([seed, 7, start, list(FAULTS).index(key)])
        fault = spec.make(source, rng, strength)
        fault.name = spec.text(strength)
        self.add(key, fault, start, strength)
        return True

    def levels(self, step):
        return {key: {"strength": self.strengths[key], "since": start, "level": FAULTS[key].level(step - start)}
                for key, (_, start) in self.active.items()}

    def counts(self, step, counts, rng):
        for fault, start in self.active.values():
            counts = fault.counts(step - start, counts, rng)
        return counts

    def lost(self, step):
        return any(fault.lost(step - start) for fault, start in self.active.values())

    def turn(self, step):
        turns = [t for t in (fault.turn(step - start) for fault, start in self.active.values()) if t is not None]
        return sum(turns[1:], turns[0]) if turns else None

    def array(self, step):
        out = {}
        for fault, start in self.active.values():
            out.update(fault.array(step - start))
        return out

    def user(self, step):
        states = [s for s in (fault.user(step - start) for fault, start in self.active.values()) if s != REST]
        return tuple(max(part) for part in zip(*states)) if states else REST

    def motion(self, step, velocity):
        for fault, start in self.active.values():
            velocity = fault.motion(step - start, velocity)
        return velocity


@dataclass(frozen=True)
class FaultSpec:
    text: Callable
    part: str
    unit: str
    low: float
    high: float
    step: float
    default: float
    make: Callable
    ramp_s: float = 0.0
    needs_user: bool = False
    needs_array: bool = False

    @property
    def label(self):
        return self.text(self.default)

    def level(self, steps):
        return 1.0 if not self.ramp_s else float(np.clip(steps * DT / self.ramp_s, 0.0, 1.0))

    def check(self, strength):
        if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not self.low <= strength <= self.high:
            raise ValueError(f"strength must be a number from {self.low:g} to {self.high:g} ({self.unit})")
        if self.unit in ("units", "pairs") and strength != int(strength):
            raise ValueError(f"strength must be a whole number of {self.unit}")

    def describe(self, key):
        return {"id": key, "label": self.label, "part": self.part, "unit": self.unit, "low": self.low,
                "high": self.high, "step": self.step, "default": self.default, "ramp_s": self.ramp_s}


def some(source, rng, share):
    return rng.permutation(source.n_units)[: round(share * source.n_units)]


FAULTS = {
    "top-units": FaultSpec(
        lambda x: f"top {x:g} units die", "implant", "units", 0, 60, 1, 10,
        lambda src, rng, x: DeadUnits(src.ranking()[: int(x)])),
    "random-units": FaultSpec(
        lambda x: f"{x:.0%} of units die", "implant", "share", 0.0, 1.0, 0.05, 0.2,
        lambda src, rng, x: DeadUnits(some(src, rng, x))),
    "missed-spikes": FaultSpec(
        lambda x: f"{x:.0%} missed spikes", "recording", "share", 0.0, 1.0, 0.05, 0.3,
        lambda src, rng, x: MissedSpikes(x)),
    "false-spikes": FaultSpec(
        lambda x: f"{x:g} Hz false spikes", "recording", "Hz", 0.0, 50.0, 1.0, 5.0,
        lambda src, rng, x: FalseSpikes(x, DT)),
    "merged-units": FaultSpec(
        lambda x: f"{x:g} merged pairs", "recording", "pairs", 0, 60, 1, 10,
        lambda src, rng, x: MergedUnits(random_pairs(src.n_units, int(x), rng))),
    "rate-drift": FaultSpec(
        lambda x: f"rate drift, sd {x:g}", "implant", "sd of log rate", 0.0, 2.0, 0.1, 0.5,
        lambda src, rng, x: RateDrift(drift_gains(src.n_units, x, rng), int(DRIFT_RAMP_S / DT), x),
        ramp_s=DRIFT_RAMP_S),
    "packet-loss": FaultSpec(
        lambda x: f"{x:.0%} packet loss", "link", "share", 0.0, 0.95, 0.05, 0.1,
        lambda src, rng, x: LinkLoss(x, seed=int(rng.integers(2**31)))),
    "delay": FaultSpec(
        lambda x: f"{x:g} ms added delay", "link", "ms", 0, 500, 20, 100,
        lambda src, rng, x: AddedDelay(x / 1000, DT)),
    "slow-loss": FaultSpec(
        lambda x: f"{x:.0%} of units die one by one", "implant", "share", 0.0, 1.0, 0.05, 0.4,
        lambda src, rng, x: SlowLoss(rng.permutation(src.n_units), x, int(SLOW_RAMP_S / DT)), ramp_s=SLOW_RAMP_S),
    "tuning-drift": FaultSpec(
        lambda x: f"tuning drift, sd {x:g} degrees", "implant", "degrees", 0.0, 120.0, 5.0, 45.0,
        lambda src, rng, x: TuningDrift(np.radians(x) * rng.standard_normal(src.n_units), int(DRIFT_RAMP_S / DT)),
        ramp_s=DRIFT_RAMP_S, needs_user=True),
    "shuffled-units": FaultSpec(
        lambda x: f"{x:.0%} of units shuffled", "recording", "share", 0.0, 1.0, 0.05, 0.2,
        lambda src, rng, x: ShuffledUnits(some(src, rng, x))),
    "noise-bursts": FaultSpec(
        lambda x: f"{x:g} noise bursts a minute", "recording", "bursts a minute", 0.0, 60.0, 1.0, 12.0,
        lambda src, rng, x: NoiseBursts(x, seed=int(rng.integers(2**31)))),
    "stuck-units": FaultSpec(
        lambda x: f"{x:.0%} of units saturated", "recording", "share", 0.0, 1.0, 0.05, 0.1,
        lambda src, rng, x: StuckUnits(some(src, rng, x), src.ceiling())),
    "spike-jitter": FaultSpec(
        lambda x: f"{x:g} ms spike jitter", "recording", "ms", 0.0, 500.0, 10.0, 100.0,
        lambda src, rng, x: SpikeJitter(x / 1000, DT)),
    "outages": FaultSpec(
        lambda x: f"link down {x:.0%} of the time, 1 s at a time", "link", "share", 0.0, 0.95, 0.05, 0.1,
        lambda src, rng, x: LinkLoss(x, burst=1.0, seed=int(rng.integers(2**31)))),
    "tired-user": FaultSpec(
        lambda x: f"user slows down by {x:.0%}", "user", "share", 0.0, 0.8, 0.05, 0.3,
        lambda src, rng, x: Tired(x, int(SLOW_RAMP_S / DT)), ramp_s=SLOW_RAMP_S, needs_user=True),
    "distracted-user": FaultSpec(
        lambda x: f"user distracted on {x:.0%} of targets", "user", "share", 0.0, 1.0, 0.05, 0.3,
        lambda src, rng, x: Distracted(x), needs_user=True),
    "cursor-gain": FaultSpec(
        lambda x: f"{x:g}x cursor speed", "cursor", "times", 0.1, 3.0, 0.1, 0.6,
        lambda src, rng, x: CursorChange(gain=x)),
    "cursor-turn": FaultSpec(
        lambda x: f"cursor turned {x:g} degrees", "cursor", "degrees", -180.0, 180.0, 5.0, 30.0,
        lambda src, rng, x: CursorChange(degrees=x)),
    "implant-age": FaultSpec(
        lambda x: f"implant {x:g} months older", "implant", "months", 0.0, 24.0, 1.0, 6.0,
        lambda src, rng, x: ImplantAge(len(src.encoder.channel), rng, **aged(x)), needs_user=True, needs_array=True),
    "sorting-mistakes": FaultSpec(
        lambda x: f"{x:.0%} of spikes given to the wrong neuron", "recording", "share", 0.0, 1.0, 0.05, 0.2,
        lambda src, rng, x: SortingMistakes(x), needs_user=True, needs_array=True),
}
FAULT_LABELS = {key: spec.label for key, spec in FAULTS.items()}


def check_fault(command):
    key = command.get("id")
    if not isinstance(key, str) or key not in FAULTS or not isinstance(command.get("on"), bool):
        raise ValueError(f"fault needs an id from {sorted(FAULTS)} and on: true or false")
    if "strength" in command:
        if not command["on"]:
            raise ValueError("strength only goes with on: true")
        FAULTS[key].check(command["strength"])
