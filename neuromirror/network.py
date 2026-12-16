import numpy as np


def linear_fill(data, missing):
    data = np.array(data, dtype=float, copy=True)
    gaps = np.flatnonzero(missing)
    if gaps.size == 0:
        return data
    known = np.flatnonzero(~missing)
    right = np.searchsorted(known, gaps)
    a, b = known[right - 1], known[right]
    weight = (gaps - a) / (b - a)
    data[..., gaps] = data[..., a] + (data[..., b] - data[..., a]) * weight
    return data


class NetworkFaults:
    def __init__(self, rate, n_samples, loss=0.0, burst=0.05, packet=4, stalls_per_minute=0.0,
                 stall=(0.1, 1.0), seed=0):
        if not 0.0 <= loss < 1.0:
            raise ValueError("loss must be in [0, 1)")
        self.rate, self.n_samples, self.packet, self.seed = rate, n_samples, packet, seed
        self.loss, self.burst, self.stalls_per_minute = loss, burst, stalls_per_minute
        rng = np.random.default_rng([seed, 100])
        packets = -(-n_samples // packet)
        lost_packets = np.zeros(packets, dtype=bool)
        if loss > 0:
            leave = min(1.0, packet / (burst * rate))
            enter = loss * leave / (1 - loss)
            bad = rng.uniform() < loss
            draws = rng.uniform(size=packets)
            for i in range(packets):
                lost_packets[i] = bad
                bad = draws[i] >= leave if bad else draws[i] < enter
        self.lost = np.repeat(lost_packets, packet)[:n_samples]
        self.events = []
        edges = np.flatnonzero(np.diff(np.concatenate([[0], self.lost.astype(int), [0]])))
        for first, last in zip(edges[::2], edges[1::2]):
            self.events.append({"kind": "loss", "onset": first / rate, "duration": (last - first) / rate,
                                "first": int(first), "last": int(last)})
        self.stalls = []
        t, duration = 0.0, n_samples / rate
        while stalls_per_minute > 0:
            t += rng.exponential(60.0 / stalls_per_minute)
            length = rng.uniform(*stall)
            if t + length > duration:
                break
            self.stalls.append((t, length))
            self.events.append({"kind": "stall", "onset": t, "duration": length})
            t += length

    @classmethod
    def from_recording(cls, recording, **options):
        return cls(recording.sampling_rate, recording.n_samples, **options)

    def keep(self, start, stop):
        return ~self.lost[start:stop]

    def release(self, sample):
        when = sample / self.rate
        for onset, length in self.stalls:
            if onset <= when < onset + length:
                return onset + length
        return when

    def received(self, data):
        known = np.flatnonzero(~self.lost)
        if known.size == 0:
            return np.empty((data.shape[0], 0)), 0
        first, last = known[0], known[-1] + 1
        return linear_fill(data[:, first:last], self.lost[first:last]), int(first)

    def describe(self):
        return {"kind": "network", "seed": self.seed, "loss": self.loss, "burst": self.burst,
                "stalls_per_minute": self.stalls_per_minute}
