import mne
import numpy as np
import pytest

from neuromirror import RecordingError, open_recording


def make_recording(folder, names=("C3..", "C4.."), name="sub_eeg.fif"):
    info = mne.create_info(list(names), 100.0, "eeg")
    data = np.arange(len(names) * 200).reshape(len(names), 200) * 1e-7
    path = folder / name
    mne.io.RawArray(data, info, verbose="error").save(path, verbose="error")
    return path, data


def test_values_survive_chunked_reading(tmp_path):
    path, data = make_recording(tmp_path)
    recording = open_recording(path)
    chunks = [recording.read(i, min(i + 64, 200)) for i in range(0, 200, 64)]
    np.testing.assert_allclose(np.hstack(chunks), data, rtol=1e-6)
    assert recording.duration == 2.0


def test_data_units_describe_what_read_returns(tmp_path):
    info = mne.create_info(["C3", "STI"], 100.0, ["eeg", "stim"])
    path = tmp_path / "mixed_eeg.fif"
    mne.io.RawArray(np.zeros((2, 50)), info, verbose="error").save(path, verbose="error")
    assert open_recording(path).data_units() == ["V", None]


def test_names_are_cleaned_and_originals_kept(tmp_path):
    path, _ = make_recording(tmp_path)
    channels = open_recording(path).channels
    assert [c.name for c in channels] == ["C3", "C4"]
    assert [c.source_name for c in channels] == ["C3..", "C4.."]


def test_names_that_would_collide_are_left_alone(tmp_path):
    path, _ = make_recording(tmp_path, names=("C3.", "C3.."))
    assert [c.name for c in open_recording(path).channels] == ["C3.", "C3.."]


def test_missing_information_is_reported(tmp_path):
    path, _ = make_recording(tmp_path)
    recording = open_recording(path)
    assert recording.reference is None
    assert recording.line_frequency is None
    assert "reference is not documented" in recording.issues
    assert "no events found" in recording.issues


def test_sidecar_files_are_used(tmp_path):
    path, _ = make_recording(tmp_path)
    (tmp_path / "sub_eeg.json").write_text(
        '{"EEGReference": "Cz", "PowerLineFrequency": 50}'
    )
    (tmp_path / "sub_channels.tsv").write_text(
        "name\ttype\tunits\nC3\tEEG\tµV\nC4\tEOG\tµV\n"
    )
    (tmp_path / "sub_events.tsv").write_text(
        "onset\tduration\ttype\n1\tn/a\tboundary\n9\t1\tlate\nn/a\t1\tbad\n"
    )
    recording = open_recording(path)
    assert recording.reference == "Cz"
    assert recording.line_frequency == 50
    assert [c.type for c in recording.channels] == ["eeg", "eog"]
    assert recording.events[0].duration is None
    assert "1 events fall outside the recording" in recording.issues
    assert any(issue.startswith("skipped an event") for issue in recording.issues)


def test_broken_sidecar_is_reported(tmp_path):
    path, _ = make_recording(tmp_path)
    (tmp_path / "sub_eeg.json").write_text("{not json")
    assert "could not read sub_eeg.json" in open_recording(path).issues


@pytest.mark.parametrize(
    "name, content, message",
    [
        ("notes.xyz", b"hello", "unsupported format"),
        ("broken.edf", b"not an edf file", "could not read"),
    ],
)
def test_bad_files_are_rejected(tmp_path, name, content, message):
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(RecordingError, match=message):
        open_recording(path)


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(RecordingError, match="file not found"):
        open_recording(tmp_path / "nothing.edf")


def test_bad_sample_range_is_rejected(tmp_path):
    path, _ = make_recording(tmp_path)
    with pytest.raises(RecordingError, match="outside"):
        open_recording(path).read(100, 500)
