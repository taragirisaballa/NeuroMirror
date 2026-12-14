import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import mne
from mne.io.constants import FIFF

READERS = {
    ".edf": mne.io.read_raw_edf,
    ".bdf": mne.io.read_raw_bdf,
    ".vhdr": mne.io.read_raw_brainvision,
    ".set": mne.io.read_raw_eeglab,
    ".fif": mne.io.read_raw_fif,
}


class RecordingError(Exception):
    pass


@dataclass(frozen=True)
class Channel:
    name: str
    source_name: str
    type: str
    unit: str | None


@dataclass(frozen=True)
class Event:
    onset: float
    duration: float | None
    label: str


@dataclass
class Recording:
    path: Path
    channels: list[Channel]
    sampling_rate: float
    n_samples: int
    events: list[Event]
    reference: str | None
    line_frequency: float | None
    issues: list[str] = field(default_factory=list)
    _raw: mne.io.BaseRaw = field(default=None, repr=False)

    @property
    def duration(self):
        return self.n_samples / self.sampling_rate

    def data_units(self):
        return [
            "V" if channel["unit"] == FIFF.FIFF_UNIT_V and kind != "stim" else None
            for channel, kind in zip(
                self._raw.info["chs"], self._raw.get_channel_types()
            )
        ]

    def read(self, start, stop):
        if not 0 <= start < stop <= self.n_samples:
            raise RecordingError(
                f"sample range {start}:{stop} is outside 0:{self.n_samples}"
            )
        return self._raw.get_data(start=start, stop=stop)


def open_recording(path):
    path = Path(path)
    if not path.is_file():
        raise RecordingError(f"file not found: {path}")
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        supported = ", ".join(sorted(READERS))
        raise RecordingError(
            f"unsupported format '{path.suffix}' (supported: {supported})"
        )
    try:
        raw = reader(path, preload=False, verbose="error")
    except Exception as error:
        raise RecordingError(f"could not read {path.name}: {error}") from error
    if raw.n_times == 0 or not raw.ch_names:
        raise RecordingError(f"{path.name} has no signal")

    issues = []
    stem = path.stem.removesuffix("_eeg")
    info = _read_json(path.with_name(f"{stem}_eeg.json"), issues)
    reference = info.get("EEGReference")
    if reference in (None, "", "n/a"):
        reference = None
        issues.append("reference is not documented")
    line_frequency = info.get("PowerLineFrequency")
    if not isinstance(line_frequency, (int, float)):
        line_frequency = None
        issues.append("power line frequency is not documented")

    _check_rates(raw, issues)
    channels = _channels(raw, path.with_name(f"{stem}_channels.tsv"), issues)
    events = _events(raw, path.with_name(f"{stem}_events.tsv"), issues)
    return Recording(
        path=path,
        channels=channels,
        sampling_rate=float(raw.info["sfreq"]),
        n_samples=raw.n_times,
        events=events,
        reference=reference,
        line_frequency=line_frequency,
        issues=issues,
        _raw=raw,
    )


def _read_json(path, issues):
    if not path.is_file():
        return {}
    try:
        content = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError):
        issues.append(f"could not read {path.name}")
        return {}
    if not isinstance(content, dict):
        issues.append(f"could not read {path.name}")
        return {}
    return content


def _read_tsv(path, issues):
    if not path.is_file():
        return []
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file, delimiter="\t"))
    except (ValueError, OSError):
        issues.append(f"could not read {path.name}")
        return []


def _check_rates(raw, issues):
    extras = raw._raw_extras[0] if raw._raw_extras else None
    if not isinstance(extras, dict) or "n_samps" not in extras:
        return
    if len(set(extras["n_samps"][extras["sel"]])) > 1:
        issues.append("channels had different sampling rates and were resampled")


def _clean_names(names):
    cleaned = [name.strip().rstrip(".") for name in names]
    return [
        new if new and cleaned.count(new) == 1 else old
        for old, new in zip(names, cleaned)
    ]


def _channels(raw, sidecar, issues):
    rows = {row.get("name"): row for row in _read_tsv(sidecar, issues)}
    header_units = getattr(raw, "_orig_units", None) or {}
    channels = []
    undeclared_types, unknown_units = [], []
    for source, name, guess in zip(
        raw.ch_names, _clean_names(raw.ch_names), raw.get_channel_types()
    ):
        row = rows.get(source) or rows.get(name) or {}
        kind = (row.get("type") or "").lower()
        if kind in ("", "n/a"):
            kind = guess
            undeclared_types.append(name)
        unit = row.get("units")
        if unit in (None, "", "n/a"):
            unit = header_units.get(source)
        if unit in (None, "", "n/a"):
            unit = None
            unknown_units.append(name)
        channels.append(Channel(name, source, kind, unit))
    if undeclared_types:
        issues.append(
            f"type not declared for {len(undeclared_types)} channels, "
            "using the reader's guess"
        )
    if unknown_units:
        issues.append(f"unit unknown for {len(unknown_units)} channels")
    if rows:
        found = {c.source_name for c in channels} | {c.name for c in channels}
        extra = [name for name in rows if name not in found]
        if extra:
            issues.append(f"{sidecar.name} lists channels not in the file: {extra}")
    return channels


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _events(raw, sidecar, issues):
    events = []
    if sidecar.is_file():
        for row in _read_tsv(sidecar, issues):
            onset = _number(row.get("onset"))
            label = next(
                (
                    row[key]
                    for key in ("trial_type", "type", "value")
                    if row.get(key) not in (None, "", "n/a")
                ),
                None,
            )
            if onset is None or label is None:
                issues.append(f"skipped an event with no onset or label: {row}")
                continue
            events.append(Event(onset, _number(row.get("duration")), label))
    else:
        for item in raw.annotations:
            events.append(
                Event(
                    float(item["onset"]),
                    float(item["duration"]),
                    str(item["description"]),
                )
            )
    if not events:
        issues.append("no events found")
    end = raw.n_times / raw.info["sfreq"]
    outside = sum(not 0 <= event.onset < end for event in events)
    if outside:
        issues.append(f"{outside} events fall outside the recording")
    return events
