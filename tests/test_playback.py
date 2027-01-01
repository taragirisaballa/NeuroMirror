import numpy as np
import pytest

from neuromirror.kinematics import r2
from neuromirror.loop_faults import FAULTS
from neuromirror.playback import R2_WINDOW_S, Recording, ReplaySession, RunningR2
from neuromirror.simulator import Calibration, Timeline
from test_closed_loop import tuned_encoder


@pytest.fixture(scope="module")
def calibration():
    cal = Calibration(tuned_encoder(), seed=0, grid=4, seconds=60, held_out=20)
    cal.prepare()
    return cal


@pytest.fixture(scope="module")
def recording(calibration):
    log = calibration.log
    velocity = log["intended"].copy()
    velocity[700:703] = np.nan
    return Recording(log["counts"].astype(float), velocity, log["cursor"], log["cursor"], log["target"],
                     fit_fraction=0.75)


def play(session, steps=None, commands=None):
    frames = []
    while not session.done and (steps is None or len(frames) < steps):
        for c in (commands or {}).get(len(frames), []):
            session.command(c)
        frames.append(session.step())
    return frames


def test_replaying_the_held_out_part_is_exactly_the_offline_prediction(recording, calibration):
    assert recording.counts.dtype == np.int64 and recording.split == 2250
    held = slice(recording.split, None)
    for source in ("recording", "simulator"):
        for hardened in (False, True):
            session = ReplaySession(recording, calibration, "wiener", hardened, source)
            frames = play(session)
            assert len(frames) == 750 and frames[-1]["done"] and not frames[-2]["done"]
            offline = session.chain("wiener", hardened, source).predict(recording.counts[held])
            assert np.array_equal([f["decoded"] for f in frames], offline)
            assert [f["velocity"] for f in frames[:3]] == recording.velocity[held][:3].tolist()
    with pytest.raises(ValueError):
        session.step()


def test_the_fit_never_sees_the_replayed_part(recording):
    changed = recording.counts.copy()
    changed[recording.split:] = 0
    other = Recording(changed, recording.velocity, recording.position, recording.cursor, recording.target,
                      fit_fraction=0.75)
    assert np.array_equal(other.chain("wiener").model.weights, recording.chain("wiener").model.weights)


def test_the_running_r2_is_r2_over_the_last_window():
    rng = np.random.default_rng(0)
    truth, predicted = rng.normal(size=(2000, 2)), rng.normal(size=(2000, 2))
    running = RunningR2(1500)
    for t, p in zip(truth, predicted):
        running.add(t, p)
    assert running.value() == pytest.approx(r2(truth[-1500:], predicted[-1500:]), abs=1e-9)
    assert RunningR2(10).value() is None
    assert R2_WINDOW_S == 30


def test_gaps_in_the_hand_signal_are_null_and_left_out_of_r2(calibration):
    log = calibration.log
    velocity = log["intended"].copy()
    velocity[2260:2263] = np.nan
    rec = Recording(log["counts"], velocity, log["cursor"], log["cursor"], log["target"], fit_fraction=0.75)
    frames = play(ReplaySession(rec, calibration), steps=20)
    assert [f["velocity"] is None for f in frames[9:14]] == [False, True, True, True, False]
    assert len(ReplaySession(rec, calibration).r2.rows) == 0
    session = ReplaySession(rec, calibration)
    play(session, steps=20)
    assert len(session.r2.rows) == 17


def test_faults_and_decoder_switches_work_on_the_real_spikes(recording, calibration):
    commands = {5: [{"type": "fault", "id": "top-units", "on": True}], 10: [{"type": "fault", "id": "delay", "on": True}],
                40: [{"type": "source", "name": "simulator"}], 60: [{"type": "decoder", "name": "kalman"}],
                70: [{"type": "fault", "id": "packet-loss", "on": True}]}
    session = ReplaySession(recording, calibration)
    frames = play(session, steps=300, commands=commands)
    dead = recording.ranking()[:10]
    counts = np.array([f["counts"] for f in frames])
    real = recording.counts[recording.split: recording.split + 300]
    assert counts[:5, dead].tolist() == real[:5, dead].tolist() and counts[5:, dead].sum() == 0 and real[5:, dead].sum() > 0
    assert all(f["applied"] == [0.0, 0.0] for f in frames[10:15]) and frames[15]["applied"] == frames[10]["decoded"]
    assert frames[39]["source"] == "recording" and frames[40]["source"] == "simulator"
    expected = calibration.chain("wiener").predict(counts[:41])
    np.testing.assert_allclose(frames[40]["decoded"], expected[-1], atol=1e-12)
    assert frames[60]["decoder"] == "kalman" and any(f["lost"] for f in frames[70:])
    assert [f["step"] - 1 for f in frames if f["commands"]] == sorted(commands)


def test_a_replay_rewinds_and_replays_like_a_session(recording, calibration):
    timeline = Timeline(ReplaySession(recording, calibration, hardened=True), every=100)
    frames = []
    for k in range(350):
        if k == 120:
            timeline.command({"type": "fault", "id": "random-units", "on": True})
        frames.append(timeline.step())
    assert timeline.frames(0, 350) == frames
    timeline.rewind(200)
    assert timeline.step() == frames[200]


def test_sliders_and_new_faults_work_on_the_real_spikes(recording, calibration):
    ceiling = recording.counts[: recording.split].max(axis=0)
    session = ReplaySession(recording, calibration)
    frames = play(session, steps=60, commands={5: [{"type": "fault", "id": "stuck-units", "on": True, "strength": 0.5}],
                                               30: [{"type": "fault", "id": "cursor-turn", "on": True, "strength": 90}]})
    stuck = session.faults.active["stuck-units"][0].units
    counts = np.array([f["counts"] for f in frames])
    assert len(stuck) == 30 and (counts[5:, stuck] == ceiling[stuck]).all()
    for f in frames[30:]:
        np.testing.assert_allclose(f["applied"], [-f["decoded"][1], f["decoded"][0]], atol=1e-12)
    for key, spec in FAULTS.items():
        command = {"type": "fault", "id": key, "on": True}
        if spec.needs_user:
            with pytest.raises(ValueError, match="already recorded"):
                session.command(command)
        else:
            session.command(command)
    assert len(session.step()["faults"]) == 16


@pytest.mark.parametrize("bad", [{"type": "driver", "name": "human"}, {"type": "hand", "move": [0.0, 0.0]},
                                 {"type": "decoder", "name": "kalman refit"}, {"type": "source", "name": "dream"}])
def test_a_replay_refuses_what_it_cannot_do(recording, calibration, bad):
    with pytest.raises(ValueError):
        ReplaySession(recording, calibration).command(bad)


def test_counts_that_are_not_whole_numbers_are_refused(recording):
    with pytest.raises(ValueError):
        Recording(recording.counts + 0.5, recording.velocity, recording.position, recording.cursor, recording.target)
