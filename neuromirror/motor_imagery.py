from pathlib import Path

import mne
import numpy as np

from .recording import open_recording

RUNS = (4, 8, 12)
LABELS = {"T1": 0, "T2": 1}
DEFAULT_ROOT = Path("data/physionet/MNE-eegbci-data/files/eegmmidb/1.0.0")


def subject_files(subject, root=DEFAULT_ROOT):
    root = Path(root)
    return [root / f"S{subject:03d}" / f"S{subject:03d}R{run:02d}.edf" for run in RUNS]


def load_trials(paths, tmin=0.5, tmax=3.5, band=(1.0, 40.0)):
    trials, labels, channels, rate = [], [], None, None
    for path in paths:
        recording = open_recording(path)
        if rate is None:
            rate = recording.sampling_rate
            channels = [c.name for c in recording.channels]
        elif recording.sampling_rate != rate:
            raise ValueError(f"{path.name} is sampled at {recording.sampling_rate} Hz, not {rate}")
        data = recording.read(0, recording.n_samples)
        data = mne.filter.filter_data(data, rate, *band, verbose="error")
        data = data - data.mean(axis=0)
        length = round((tmax - tmin) * rate)
        for event in recording.events:
            if event.label not in LABELS:
                continue
            start = round((event.onset + tmin) * rate)
            if start + length <= recording.n_samples:
                trials.append(data[:, start : start + length])
                labels.append(LABELS[event.label])
    return np.array(trials), np.array(labels), channels, rate
