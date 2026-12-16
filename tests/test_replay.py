import sys
import threading
import time

import mne
import numpy as np
import pytest

from neuromirror import open_recording
from neuromirror.receiver import compare, receive
from neuromirror.network import NetworkFaults
from neuromirror.replay import Replay, ReplayError
from neuromirror.scenarios import Blinks, LineNoise


def make_recording(folder, seconds=2.0, rate=100.0, names=("C3", "C4", "Cz")):
    n = int(seconds * rate)
    rng = np.random.default_rng(0)
    info = mne.create_info(list(names), rate, "eeg")
    raw = mne.io.RawArray(rng.normal(0, 2e-5, (3, n)), info, verbose="error")
    raw.set_annotations(mne.Annotations([0.5, 1.234], [0.1, 0.1], ["left", "right"]))
    path = folder / "test_eeg.fif"
    raw.save(path, fmt="double", verbose="error")
    return open_recording(path)


def stream(recording, name, **options):
    replay = Replay(recording, name=name, linger=0.5, **options)
    replay.start(wait_for_receiver=10)
    received = receive(name, timeout=10, idle=1.0)
    log = replay.join()
    return replay, received, log


def test_replay_delivers_every_sample_exactly_and_never_early(tmp_path):
    recording = make_recording(tmp_path)
    replay, received, log = stream(recording, "nm-test-exact")
    report = compare(recording, received)
    assert replay.state == "finished"
    assert report["values_exact"]
    assert report["names_match"]
    assert report["timestamp_gaps"] == 0
    assert report["early_samples"] == 0
    assert report["events_received"] == 2
    assert report["early_events"] == 0
    assert [label for _, _, label in received.events] == ["left", "right"]
    assert log.stops[-1] == recording.n_samples
    assert np.all(log.lateness >= 0)
    assert report["delay_ms"]["max"] < 200


def test_pause_keeps_every_sample(tmp_path):
    recording = make_recording(tmp_path)
    replay = Replay(recording, name="nm-test-pause", linger=0.5)
    replay.start(wait_for_receiver=10)

    def pause_mid_run():
        while replay.state != "running":
            time.sleep(0.01)
        time.sleep(0.5)
        replay.pause()
        time.sleep(0.6)
        replay.resume()

    threading.Thread(target=pause_mid_run, daemon=True).start()
    received = receive("nm-test-pause", timeout=10, idle=1.0)
    replay.join()
    report = compare(recording, received)
    assert report["values_exact"]
    assert report["early_samples"] == 0
    assert report["timestamp_gaps"] == 1
    assert np.max(np.diff(received.timestamps)) > 0.5


def test_recording_without_events_streams_without_waiting(tmp_path):
    recording = make_recording(tmp_path)
    recording.events = []
    _, received, _ = stream(recording, "nm-test-no-events")
    report = compare(recording, received)
    assert report["values_exact"]
    assert report["events_received"] == 0
    assert report["delay_ms"]["max"] < 200


def test_replay_fails_clearly_without_receiver(tmp_path):
    recording = make_recording(tmp_path)
    with pytest.raises(ReplayError, match="no receiver"):
        Replay(recording, name="nm-test-nobody").run(wait_for_receiver=0.5)


def test_odd_chunk_size_is_exact_and_runs_in_real_time(tmp_path):
    recording = make_recording(tmp_path)
    replay, received, log = stream(recording, "nm-test-odd", chunk_size=7)
    report = compare(recording, received)
    assert report["values_exact"] and report["timestamp_gaps"] == 0
    assert report["early_samples"] == 0
    assert log.stops[-1] == recording.n_samples and np.all(np.diff(log.starts) == 7)
    assert replay.realtime_active == (sys.platform == "darwin")


def test_scenarios_arrive_exactly_as_applied_offline(tmp_path):
    recording = make_recording(tmp_path, seconds=20.0, names=("Fp1", "Fp2", "Cz"))
    scenarios = [Blinks.from_recording(recording, per_minute=30, seed=4),
                 LineNoise.from_recording(recording, frequency=10.0, seed=4)]
    replay, received, log = stream(recording, "nm-test-scenarios", chunk_size=7, scenarios=scenarios)
    expected = recording.read(0, recording.n_samples)
    for scenario in scenarios:
        expected = scenario.transform(expected, 0)
    assert scenarios[0].events
    np.testing.assert_array_equal(received.data, expected.T)
    assert not np.array_equal(received.data, recording.read(0, recording.n_samples).T)


def test_network_faults_drop_and_hold_samples_over_lsl(tmp_path):
    recording = make_recording(tmp_path, seconds=8.0)
    faults = NetworkFaults.from_recording(recording, loss=0.05, burst=0.1, seed=3)
    faults.stalls = [(4.0, 0.5)]
    replay, received, log = stream(recording, "nm-test-network", network=faults)
    kept = ~faults.lost
    expected = recording.read(0, recording.n_samples).T[kept]
    np.testing.assert_array_equal(received.data, expected)
    due = replay.schedule.due(np.arange(recording.n_samples))[kept]
    np.testing.assert_allclose(received.timestamps, due, rtol=0, atol=1e-9)
    held = (due >= replay.schedule.due(400)) & (due < replay.schedule.due(440))
    delay = received.arrivals - received.timestamps
    assert held.any()
    assert np.all(received.arrivals[held] >= replay.schedule.due(450) - 1e-3)
    assert delay[~held].max() < 0.1 + 0.05
