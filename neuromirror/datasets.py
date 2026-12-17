from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .motor_imagery import DEFAULT_ROOT, RUNS, subject_files
from .recording import open_recording


@dataclass
class Run:
    subject: int
    index: int
    seed: int
    sampling_rate: float
    channels: list
    events: list
    data: np.ndarray

    @property
    def n_samples(self):
        return self.data.shape[1]

    @property
    def names(self):
        return [c.name for c in self.channels]

    def read(self, start, stop):
        return self.data[:, start:stop]

    def transformed(self, scenarios):
        data = self.data
        for scenario in scenarios:
            data = scenario.transform(data, 0)
        return Run(self.subject, self.index, self.seed, self.sampling_rate, self.channels,
                   self.events, data)


class PhysionetImagery:
    name = "PhysioNet EEG motor imagery, left/right fist (runs 4, 8, 12)"
    rate = 160.0
    classes = {"T1": 0, "T2": 1}
    states = {"T0": 0, "T1": 1, "T2": 2}

    def __init__(self, root=DEFAULT_ROOT):
        self.root = Path(root)

    def subjects(self):
        return [s for s in range(1, 110) if all(p.is_file() for p in subject_files(s, self.root))]

    def recordings(self, subject):
        return [open_recording(path) for path in subject_files(subject, self.root)]

    def runs(self, subject):
        return [Run(subject, number, subject * 100 + number, r.sampling_rate, r.channels, r.events,
                    r.read(0, r.n_samples)) for r, number in zip(self.recordings(subject), RUNS)]
