import numpy as np
import pytest

pytest.importorskip("pynwb")

from neuromirror.session import open_session
from neuromirror.session_replay import WATERMARK, SessionReplay, compare_session, receive_session, trial_events
from test_session import write_nwb


def poisson_spikes(units=4, seconds=2.0, rate=40.0, seed=0):
    rng = np.random.default_rng(seed)
    return [np.unique(rng.integers(1, round(seconds * 1000), rng.poisson(rate * seconds))) / 1000
            for _ in range(units)]


def stream(session, name, **options):
    replay = SessionReplay(session, name=name, linger=0.5, **options)
    replay.start(wait_for_receiver=10)
    received = receive_session(name, timeout=10, idle=1.0)
    replay.join()
    return replay, received


@pytest.mark.parametrize("speed", [1.0, 10.0])
def test_spikes_behavior_and_events_arrive_exactly(tmp_path, speed):
    with open_session(write_nwb(tmp_path / "s.nwb", spikes=poisson_spikes())) as session:
        replay, received = stream(session, f"nm-test-session-{speed:g}", signals=("hand_vel",), speed=speed)
        report = compare_session(replay, received)
        assert replay.state == "finished"
        assert report["spikes received"] == report["spikes sent"] == session.spikes.count
        assert all(v for k, v in report.items() if not k.startswith("spikes "))
        stamps = received.spike_stamps[received.spikes[:, 0] != WATERMARK]
        ticks = received.spikes[received.spikes[:, 0] != WATERMARK, 1]
        np.testing.assert_allclose(np.diff(stamps), np.diff(ticks) * 0.001 / speed, atol=1e-9)
        assert np.all(received.arrivals - received.spike_stamps > -1e-3)


def test_watermarks_close_every_period_even_without_spikes(tmp_path):
    with open_session(write_nwb(tmp_path / "s.nwb", spikes=[[0.001], [1.999]])) as session:
        replay, received = stream(session, "nm-test-quiet", speed=10.0, period=0.05)
        marks = received.spikes[received.spikes[:, 0] == WATERMARK, 1]
        assert marks.tolist() == list(range(50, 2001, 50))
        assert compare_session(replay, received)["watermarks contiguous"]


def test_window_keeps_only_spikes_inside_it(tmp_path):
    with open_session(write_nwb(tmp_path / "s.nwb", spikes=[[0.101, 0.5, 0.9, 1.5]])) as session:
        replay = SessionReplay(session, start=0.5, stop=1.0)
        assert replay.ticks.tolist() == [500, 900]
        assert [label for _, label in replay.events] == ["trial 0 stop"]


def test_trial_events_skip_missing_times():
    trials = {"start_time": np.array([0.0, 1.0]), "move_onset_time": np.array([0.3, np.nan]),
              "split": np.array(["a", "b"])}
    assert trial_events(trials) == [(0.0, "trial 0 start"), (0.3, "trial 0 move_onset"), (1.0, "trial 1 start")]


def test_irregular_signal_is_refused(tmp_path):
    with open_session(write_nwb(tmp_path / "s.nwb")) as session:
        session.signals["hand_vel"].rate = None
        with pytest.raises(ValueError, match="irregular"):
            SessionReplay(session, signals=("hand_vel",))


def test_live_decoding_over_lsl_matches_offline_bins(tmp_path):
    import threading

    from neuromirror.kinematics import KalmanFilter, WienerFilter
    from neuromirror.spikes import bin_counts, decode_live

    with open_session(write_nwb(tmp_path / "s.nwb", spikes=poisson_spikes(units=5))) as session:
        keep = np.array([True, False, True, True, False])
        ticks, units = session.spikes.merged()
        inside = keep[units]
        counts = bin_counts(ticks[inside], (np.cumsum(keep) - 1)[units[inside]], 3, 20, 0, 2000)
        targets = np.random.default_rng(0).normal(size=(len(counts), 2))
        models = [WienerFilter(history=3).fit([counts], [targets]), KalmanFilter().fit([counts], [targets])]
        replay = SessionReplay(session, speed=10.0, stop=2.0, name="nm-test-decode", linger=0.5,
                               events=False)
        out = {}
        receiver = threading.Thread(target=lambda: out.update(r=decode_live("nm-test-decode", models, keep, 20,
                                                                             timeout=10, idle=1.0)))
        receiver.start()
        replay.run(wait_for_receiver=10)
        receiver.join()
        predictions, timing, binner = out["r"]
        assert binner.late == 0 and not binner.gaps and len(timing) == len(counts) == 100
        for model, live in zip(models, predictions):
            np.testing.assert_array_equal(live, model.predict(counts))


def test_live_decoding_gives_up_when_nothing_arrives(tmp_path):
    from mne_lsl.lsl import StreamInfo, StreamOutlet

    from neuromirror.spikes import decode_live

    info = StreamInfo("nm-test-silent-spikes", "Spikes", 2, 0.0, "float64", "nm-test-silent")
    info.desc.append_child_value("first_tick", "0")
    outlet = StreamOutlet(info)
    with pytest.raises(TimeoutError, match="no spikes arrived"):
        decode_live("nm-test-silent", [], np.array([True]), 20, timeout=2.0)
    del outlet


def test_lost_packets_are_found_from_watermarks_and_decoded_like_offline(tmp_path):
    import threading

    from neuromirror.kinematics import Chain, KalmanFilter, WienerFilter
    from neuromirror.network import NetworkFaults
    from neuromirror.spikes import bin_counts, decode_live, incomplete_bins, without_lost

    with open_session(write_nwb(tmp_path / "s.nwb", spikes=poisson_spikes(units=3, seconds=4.0))) as session:
        keep = np.ones(3, dtype=bool)
        probe = SessionReplay(session, stop=4.0, period=0.01)
        network = NetworkFaults(1.0 / probe.period_seconds, probe.n_periods, loss=0.2, burst=0.05, packet=1, seed=3)
        network.lost[-1] = False
        ticks, units = session.spikes.merged()
        t, u = without_lost(ticks, units, network.lost, 0, probe.period)
        counts = bin_counts(t, u, 3, 20, 0, 4000)
        complete = ~incomplete_bins(network.lost, 0, probe.period, 20, len(counts))
        targets = np.random.default_rng(0).normal(size=(len(counts), 2))
        chains = [Chain(m.fit([counts], [targets]), gaps=g) for m in (WienerFilter(history=3), KalmanFilter())
                  for g in (False, True)]
        replay = SessionReplay(session, speed=10.0, stop=4.0, name="nm-test-lossy", linger=0.5, events=False,
                               network=network)
        out = {}
        receiver = threading.Thread(target=lambda: out.update(r=decode_live("nm-test-lossy", chains, keep, 20,
                                                                             timeout=10, idle=1.0)))
        receiver.start()
        replay.run(wait_for_receiver=10)
        receiver.join()
        predictions, timing, binner = out["r"]
        assert replay.error is None and binner.late == 0 and len(timing) == len(counts) == 200
        assert 0 < (~complete).sum() and np.array_equal(binner.complete, complete)
        for chain, live in zip(chains, predictions):
            np.testing.assert_array_equal(live, chain.predict(counts, complete))
