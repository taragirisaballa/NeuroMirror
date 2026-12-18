from datetime import datetime, timezone
from fractions import Fraction

import numpy as np
import pytest

pynwb = pytest.importorskip("pynwb")
from pynwb import NWBHDF5IO, NWBFile, TimeSeries
from pynwb.behavior import Position, SpatialSeries

from neuromirror.session import SessionError, finest_grid, open_session, to_ticks


def write_nwb(path, spikes=None, rate=1000.0, seconds=2.0, timestamps=False, trials=True):
    nwb = NWBFile("test session", "test", datetime(2020, 1, 1, tzinfo=timezone.utc))
    n = round(seconds * rate)
    velocity = np.column_stack([np.sin(np.arange(n) / 50), np.cos(np.arange(n) / 50)])
    module = nwb.create_processing_module("behavior", "behavior")
    if timestamps:
        stamps = np.arange(n) / rate + 0.25
        module.add(TimeSeries(name="hand_vel", data=velocity, unit="cm/s", timestamps=stamps))
    else:
        module.add(TimeSeries(name="hand_vel", data=velocity, unit="cm/s", rate=rate, starting_time=0.25))
    position = Position(name="Position")
    position.add_spatial_series(SpatialSeries(name="hand_pos", data=velocity * 2, reference_frame="center",
                                              rate=rate, starting_time=0.25, conversion=0.01))
    module.add(position)
    spikes = spikes if spikes is not None else [[0.004, 0.015, 1.2], [0.5, 0.505, 0.51]]
    nwb.add_unit_column("heldout", "held out")
    for i, times in enumerate(spikes):
        nwb.add_unit(spike_times=times, heldout=bool(i % 2))
    if trials:
        nwb.add_trial_column("split", "split")
        nwb.add_trial_column("move_onset_time", "move onset")
        nwb.add_trial(start_time=0.0, stop_time=0.9, split="train", move_onset_time=0.3)
        nwb.add_trial(start_time=1.0, stop_time=1.9, split="val", move_onset_time=np.nan)
    with NWBHDF5IO(str(path), "w") as io:
        io.write(nwb)
    return path


def test_spikes_become_integer_ticks_on_the_finest_exact_grid(tmp_path):
    with open_session(write_nwb(tmp_path / "s.nwb")) as session:
        spikes = session.spikes
        assert spikes.resolution == Fraction(1, 1000)
        assert [t.tolist() for t in spikes.ticks] == [[4, 15, 1200], [500, 505, 510]]
        assert spikes.count == 6
        np.testing.assert_allclose(spikes.times(0), [0.004, 0.015, 1.2], atol=1e-12)
        assert spikes.columns["heldout"].tolist() == [False, True]


def test_ticks_avoid_float_bin_edges():
    times = np.arange(1, 2001) * 0.001
    assert np.sum(np.floor(times / 0.005) != np.arange(1, 2001) // 5) > 0
    assert np.array_equal(to_ticks(times, Fraction(1, 1000)) // 5, np.arange(1, 2001) // 5)


def test_grid_falls_back_when_times_are_on_none():
    assert finest_grid(np.array([0.1, 0.2])) == Fraction(1, 10)
    assert finest_grid(np.array([1 / 30000, 7 / 30000])) == Fraction(1, 30000)
    assert finest_grid(np.array([0.1234567891])) is None


def test_off_grid_spikes_are_rounded_to_a_microsecond_and_reported(tmp_path):
    path = write_nwb(tmp_path / "s.nwb", spikes=[[0.1234567891, 0.5]])
    with open_session(path) as session:
        assert session.spikes.resolution == Fraction(1, 10**6)
        assert session.spikes.ticks[0].tolist() == [123457, 500000]
        assert any("no common grid" in issue for issue in session.issues)


def test_merged_spikes_are_in_time_order_with_units(tmp_path):
    with open_session(write_nwb(tmp_path / "s.nwb", spikes=[[0.002, 0.003], [0.001, 0.003]])) as session:
        ticks, units = session.spikes.merged()
        assert ticks.tolist() == [1, 2, 3, 3]
        assert units.tolist() == [1, 0, 0, 1]


@pytest.mark.parametrize("timestamps", [False, True])
def test_signals_are_found_inside_containers_with_their_timing(tmp_path, timestamps):
    with open_session(write_nwb(tmp_path / "s.nwb", timestamps=timestamps)) as session:
        assert set(session.signals) == {"hand_vel", "hand_pos"}
        velocity = session.signals["hand_vel"]
        assert velocity.rate == pytest.approx(1000.0)
        assert velocity.start == pytest.approx(0.25)
        assert velocity.columns == ["hand_vel_0", "hand_vel_1"]
        assert velocity.read(0, 3).shape == (3, 2)
        np.testing.assert_allclose(velocity.timestamps(0, 3), [0.25, 0.251, 0.252])
        position = session.signals["hand_pos"]
        assert position.path == "processing/behavior/Position/hand_pos"
        np.testing.assert_allclose(position.read(0, 2), 0.02 * velocity.read(0, 2))


def test_irregular_timestamps_are_kept_and_reported(tmp_path):
    path = tmp_path / "s.nwb"
    nwb = NWBFile("x", "x", datetime(2020, 1, 1, tzinfo=timezone.utc))
    nwb.add_acquisition(TimeSeries(name="lever", data=np.arange(4.0), unit="V",
                                   timestamps=[0.0, 0.1, 0.25, 0.3]))
    with NWBHDF5IO(str(path), "w") as io:
        io.write(nwb)
    with open_session(path) as session:
        lever = session.signals["lever"]
        assert lever.rate is None
        np.testing.assert_allclose(lever.timestamps(), [0.0, 0.1, 0.25, 0.3])
        assert any("irregular" in issue for issue in session.issues)
        assert session.spikes is None


def test_trials_table_keeps_every_column(tmp_path):
    with open_session(write_nwb(tmp_path / "s.nwb")) as session:
        assert session.trials["split"].tolist() == ["train", "val"]
        assert session.trials["start_time"].tolist() == [0.0, 1.0]
        assert np.isnan(session.trials["move_onset_time"][1])


def test_unsorted_spikes_are_sorted_and_reported(tmp_path):
    with open_session(write_nwb(tmp_path / "s.nwb", spikes=[[0.3, 0.1, 0.2]])) as session:
        assert session.spikes.ticks[0].tolist() == [1, 2, 3]
        assert any("out of order" in issue for issue in session.issues)


def test_missing_file_is_an_error(tmp_path):
    with pytest.raises(SessionError):
        open_session(tmp_path / "nope.nwb")
