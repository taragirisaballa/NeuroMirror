import threading

import numpy as np
import pytest

pytest.importorskip("pynwb")

from neuromirror.live_decoder import SCALE, LiveDecoder, binned_signal, first_bin
from neuromirror.session import open_session
from neuromirror.session_replay import SessionReplay
from neuromirror.spikes import bin_counts
from test_session import write_nwb
from test_session_replay import poisson_spikes


def test_targets_are_bin_means_of_the_samples_inside_each_bin(tmp_path):
    with open_session(write_nwb(tmp_path / "s.nwb")) as session:
        signal = session.signals["hand_vel"]
        values = signal.read()
        binned = binned_signal(signal, 0.001, 20, 120)
        assert np.isnan(binned[:12]).all()
        np.testing.assert_allclose(binned[12], values[:10].mean(axis=0))
        np.testing.assert_allclose(binned[13], values[10:30].mean(axis=0))
        np.testing.assert_allclose(binned[112], values[1990:2000].mean(axis=0))
        assert np.isnan(binned[113:]).all()


@pytest.mark.parametrize("first, watermark, expected", [(0, 10, 0), (0, 50, 60), (0, 60, 60), (5, 15, 5), (5, 45, 45)])
def test_joining_late_starts_at_the_next_whole_bin(first, watermark, expected):
    assert first_bin(first, watermark, 10, 20) == expected


@pytest.mark.parametrize("model, hardened, start", [("wiener", False, 0.0), ("kalman", True, 0.5)])
def test_decoded_stream_is_the_offline_prediction(tmp_path, model, hardened, start):
    from mne_lsl.lsl import StreamInlet, resolve_streams

    name = f"nm-test-decoded-{model}"
    with open_session(write_nwb(tmp_path / "s.nwb", spikes=poisson_spikes(units=4))) as session:
        decoder = LiveDecoder(session, model=model, hardened=hardened, fit_until=1.0)
        keep = decoder.keep
        ticks, units = session.spikes.merged()
        inside = keep[units]
        first = round(start * 1000)
        counts = bin_counts(ticks[inside], (np.cumsum(keep) - 1)[units[inside]], int(keep.sum()), 20, first, 2000)
        replay = SessionReplay(session, speed=10.0, start=start, stop=2.0, name=name, linger=0.5, events=False,
                               start_delay=3.0)
        logs, out = [], {}
        thread = threading.Thread(target=lambda: out.update(r=decoder.stream(name, wait=10, idle=1.0,
                                                                              log=logs.append)))
        thread.start()
        replay.start(wait_for_receiver=10)
        found = resolve_streams(timeout=5.0, name=f"{name}-decoded-{decoder.key}")
        inlet = StreamInlet(found[0])
        inlet.open_stream(timeout=5.0)
        values, stamps = [], []
        while sum(map(len, stamps)) < len(counts) and thread.is_alive():
            chunk, times = inlet.pull_chunk(timeout=0.05)
            if len(times):
                values.append(np.array(chunk)), stamps.append(np.array(times))
        del inlet
        thread.join(30)
        replay.join()
        values, stamps = np.vstack(values), np.concatenate(stamps)
        assert out["r"] == {"bins": len(counts), "incomplete": 0, "late": 0, "gaps": 0}
        np.testing.assert_array_equal(values, decoder.chain.predict(counts) / SCALE)
        np.testing.assert_allclose(np.diff(stamps), 0.002, atol=1e-9)
        np.testing.assert_allclose(stamps[0], replay._clock + decoder.clock_offset + 0.002, atol=1e-6)
        assert any("inside the 0-1 s" in line for line in logs)


def test_decoder_refuses_a_recording_with_other_units(tmp_path):
    with open_session(write_nwb(tmp_path / "a.nwb", spikes=poisson_spikes(units=4))) as session:
        decoder = LiveDecoder(session, fit_until=1.0)
    with open_session(write_nwb(tmp_path / "b.nwb", spikes=poisson_spikes(units=3))) as other:
        replay = SessionReplay(other, name="nm-test-mismatch", events=False, linger=0.0)
        replay.start(wait_for_receiver=10)
        with pytest.raises(ValueError, match="don't match"):
            decoder.stream("nm-test-mismatch", wait=10, log=lambda _: None)
        replay.stop()
        replay._thread.join(10)


def test_unknown_target_is_refused(tmp_path):
    with open_session(write_nwb(tmp_path / "s.nwb", spikes=poisson_spikes())) as session:
        with pytest.raises(ValueError, match="no signal named cursor"):
            LiveDecoder(session, target="cursor")
