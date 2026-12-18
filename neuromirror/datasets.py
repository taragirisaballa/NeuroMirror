import re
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


class BidsDataset:
    name = "BIDS dataset"
    folder = None
    files = "*_eeg.*"
    rate = None
    classes = {}
    states = None
    picks = None
    trial = (0.5, 3.5)
    line_frequency = 60.0
    complete = 1

    def __init__(self, root="data/openneuro"):
        self.root = Path(root) / self.folder

    def labels(self):
        return sorted(p.name for p in self.root.glob("sub-*") if p.is_dir())

    def subjects(self):
        return [i + 1 for i, label in enumerate(self.labels()) if len(self.paths(i + 1)) >= self.complete]

    def paths(self, subject):
        folder = self.root / self.labels()[subject - 1]
        return sorted(p for p in folder.rglob(self.files) if not p.name.endswith(".part"))

    def recordings(self, subject):
        return [open_recording(path) for path in self.paths(subject)]

    def runs(self, subject):
        out = []
        for i, (path, r) in enumerate(zip(self.paths(subject), self.recordings(subject))):
            match = re.search(r"_run-(\d+)_", path.name)
            number = int(match.group(1)) if match else i + 1
            out.append(Run(subject, number, subject * 100 + number, r.sampling_rate, r.channels, r.events,
                           r.read(0, r.n_samples)))
        return out


class LowCostImagery(BidsDataset):
    name = "OpenNeuro ds003810: hand motor imagery vs rest, 15-channel low-cost EEG (runs 1-4)"
    folder = "ds003810"
    files = "*_run-[1-4]_eeg.edf"
    complete = 4
    rate = 125.0
    line_frequency = 50.0
    # events.json: 772 = rest, 770 = motor imagery; OpenViBE names those codes Tongue and Right
    classes = {"OVTK_GDF_Tongue": 0, "OVTK_GDF_Right": 1}
    picks = ["F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6"]


class SitStandImagery(BidsDataset):
    name = "OpenNeuro ds005342: sit-to-stand and stand-to-sit motor imagery vs idle, 17-channel EEG"
    folder = "ds005342"
    files = "*_eeg.set"
    workers = 4
    rate = 250.0
    classes = {"1": 1, "2": 0, "3": 1, "4": 0}
    picks = ["F3", "Fz", "F4", "FC5", "FC1", "FC2", "FC6", "C3", "Cz", "C4", "CP5", "CP1", "CP2", "CP6",
             "P3", "Pz", "P4"]


class PhysionetBids(BidsDataset):
    name = "OpenNeuro ds004362: the PhysioNet motor imagery runs 4, 8, 12 in BIDS (EEGLAB files)"
    folder = "ds004362"
    complete = 3
    rate = 160.0
    classes = {"TASK2T1": 0, "TASK2T2": 1}
    picks = [p + s for p in ("Fc", "C", "Cp") for s in ("5", "3", "1", "z", "2", "4", "6")]

    def paths(self, subject):
        folder = self.root / self.labels()[subject - 1] / "eeg"
        return sorted((p for p in folder.glob("*_run-*_eeg.set") if re.search(r"_run-(4|8|12)_", p.name)),
                      key=lambda p: int(re.search(r"_run-(\d+)_", p.name).group(1)))


class MatrixSpeller(BidsDataset):
    name = "OpenNeuro ds006593: P300 single-character speller, target vs non-target flashes, 19-channel dry EEG"
    folder = "ds006593"
    files = "*_eeg.vhdr"
    rate = 300.0
    classes = {"nontarget": 0, "target": 1}
    picks = ["Fz", "Cz", "Pz", "P3", "P4", "T5", "T6", "O1", "O2"]
    trial = (0.0, 0.8)
    balanced = True
    saccade_hold = 0.3
    inquiry_gap = 1.0


class PhysionetImagery:
    name = "PhysioNet EEG motor imagery, left/right fist (runs 4, 8, 12)"
    rate = 160.0
    classes = {"T1": 0, "T2": 1}
    states = {"T0": 0, "T1": 1, "T2": 2}
    picks = [p + s for p in ("Fc", "C", "Cp") for s in ("5", "3", "1", "z", "2", "4", "6")]
    trial = (0.5, 3.5)
    line_frequency = 60.0

    def __init__(self, root=DEFAULT_ROOT):
        self.root = Path(root)

    def subjects(self):
        return [s for s in range(1, 110) if all(p.is_file() for p in subject_files(s, self.root))]

    def recordings(self, subject):
        return [open_recording(path) for path in subject_files(subject, self.root)]

    def runs(self, subject):
        return [Run(subject, number, subject * 100 + number, r.sampling_rate, r.channels, r.events,
                    r.read(0, r.n_samples)) for r, number in zip(self.recordings(subject), RUNS)]
