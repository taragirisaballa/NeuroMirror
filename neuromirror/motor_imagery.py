from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

from .recording import RecordingError, open_recording

RUNS = (4, 8, 12)
LABELS = {"T1": 0, "T2": 1}
DEFAULT_ROOT = Path("data/physionet/MNE-eegbci-data/files/eegmmidb/1.0.0")
FILTERS = ("fir", "zero_phase", "causal")


def subject_files(subject, root=DEFAULT_ROOT):
    root = Path(root)
    return [root / f"S{subject:03d}" / f"S{subject:03d}R{run:02d}.edf" for run in RUNS]


def bandpass(data, rate, band, method="fir"):
    if method == "fir":
        return mne.filter.filter_data(data, rate, *band, verbose="error")
    sos = butter(4, band, btype="bandpass", fs=rate, output="sos")
    if method == "zero_phase":
        return sosfiltfilt(sos, data, axis=-1)
    if method == "causal":
        return sosfilt(sos, data, axis=-1)
    raise ValueError(f"unknown filter '{method}' (choose from {', '.join(FILTERS)})")


def load_trials(paths, tmin=0.5, tmax=3.5, band=(1.0, 40.0), method="fir", scenarios=None,
                cleaner=None):
    trials, labels, channels, rate = [], [], None, None
    for path in paths:
        recording = open_recording(path)
        if rate is None:
            rate = recording.sampling_rate
            channels = [c.name for c in recording.channels]
        elif recording.sampling_rate != rate:
            raise ValueError(f"{path.name} is sampled at {recording.sampling_rate} Hz, not {rate}")
        data = recording.read(0, recording.n_samples)
        for scenario in scenarios(recording) if scenarios else ():
            data = scenario.transform(data, 0)
        data = bandpass(data, rate, band, method)
        if cleaner is not None:
            data = cleaner(data)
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


def load_dataset(
    band=(1.0, 40.0), method="fir", rate=160.0, root=DEFAULT_ROOT, tmin=0.5, tmax=3.5,
    scenarios=None,
):
    trials, labels, subjects, skipped = [], [], [], {}
    channels = None
    for subject in range(1, 110):
        paths = subject_files(subject, root)
        if not all(path.is_file() for path in paths):
            skipped[subject] = "files missing"
            continue
        try:
            X, y, channels_here, rate_here = load_trials(
                paths, tmin=tmin, tmax=tmax, band=band, method=method, scenarios=scenarios
            )
        except (RecordingError, ValueError) as error:
            skipped[subject] = str(error)
            continue
        if rate_here != rate:
            skipped[subject] = f"sampled at {rate_here} Hz"
            continue
        trials.append(X)
        labels.append(y)
        subjects.append(np.full(len(y), subject))
        channels = channels_here
    return trials, labels, subjects, channels, skipped


def crop(trials, rate, start, length, trial_start=0.0):
    first = round((start - trial_start) * rate)
    if first < 0:
        raise ValueError(f"window starts before the trial ({start} < {trial_start})")
    stop = first + round(length * rate)
    if stop > trials.shape[-1]:
        raise ValueError("window runs past the end of the trial")
    return trials[..., first:stop]
