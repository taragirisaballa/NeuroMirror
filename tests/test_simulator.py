import json
from pathlib import Path

import numpy as np
import pytest

from neuromirror import mc_rtt
from neuromirror.simulator import FAULT_LABELS, FAULTS, Calibration, Session, Timeline, rebuild
from test_closed_loop import tuned_encoder

COMMANDS = {
    40: {"type": "fault", "id": "random-units", "on": True},
    90: {"type": "hardening", "on": True},
    150: {"type": "fault", "id": "delay", "on": True},
    200: {"type": "decoder", "name": "kalman"},
    260: {"type": "fault", "id": "random-units", "on": False},
    300: {"type": "fault", "id": "packet-loss", "on": True},
    330: {"type": "fault", "id": "delay", "on": False},
}


@pytest.fixture(scope="module")
def calibration():
    return Calibration(tuned_encoder(), seed=0, grid=4, seconds=60, held_out=20)


def drive(calibration, steps=400, commands=COMMANDS, **config):
    session = Session(calibration, **config)
    frames = []
    for k in range(steps):
        if k in commands:
            session.command(commands[k])
        frames.append(session.step())
    return session, frames


def test_a_session_rebuilt_from_its_command_log_matches_every_step(calibration):
    original, frames = drive(calibration)
    assert [step for step, _ in original.commands] == sorted(COMMANDS)
    _, replayed = drive(calibration, commands=dict(original.commands))
    assert replayed == frames
    middle = rebuild(calibration, "wiener", False, original.commands, 250)
    assert middle.steps == 250
    assert middle.step() == frames[250]


def test_each_command_takes_effect_on_the_step_it_arrives(calibration):
    _, plain = drive(calibration, commands={})
    session, frames = drive(calibration, steps=41)
    dead = session.faults.active["random-units"][0].units
    _, frames = drive(calibration)
    assert plain[:40] == frames[:40]
    assert frames[39]["faults"] == [] and frames[40]["faults"] == ["random-units"]
    counts = np.array([f["counts"] for f in frames])
    assert len(dead) == 12
    assert counts[40:260, dead].sum() == 0 and counts[260:, dead].sum() > 0 and counts[:40, dead].sum() > 0
    assert not frames[89]["hardened"] and frames[90]["hardened"]
    assert frames[199]["decoder"] == "wiener" and frames[200]["decoder"] == "kalman"
    assert all(f["applied"] == [0.0, 0.0] for f in frames[150:155]) and frames[155]["applied"] != [0.0, 0.0]
    assert frames[330]["applied"] == frames[330]["decoded"] and frames[329]["applied"] != frames[329]["decoded"]
    assert not any(f["lost"] for f in frames[:300]) and any(f["lost"] for f in frames[300:])
    assert [(f["step"] - 1, c) for f in frames for c in f["commands"]] == sorted(COMMANDS.items())
    assert set(session.timing) == {"user", "encoder", "faults", "decoder", "task"}


def test_a_switched_in_wiener_filter_decodes_as_if_it_had_been_running_all_along(calibration):
    switches = {60: {"type": "decoder", "name": "kalman"}, 100: {"type": "decoder", "name": "wiener"}}
    _, frames = drive(calibration, steps=140, commands=switches)
    expected = calibration.chain("wiener").predict(np.array([f["counts"] for f in frames]))
    np.testing.assert_allclose([f["decoded"] for f in frames[100:]], expected[100:], atol=1e-12)
    assert not np.allclose([f["decoded"] for f in frames[60:100]], expected[60:100])


def test_the_running_score_matches_the_task(calibration):
    session, frames = drive(calibration, steps=4000, commands={})
    task, last = session.task.score(), frames[-1]["score"]
    assert (last["correct"], last["wrong"], last["timed_out"]) == (task["correct"], task["wrong"], task["timed out"])
    assert last["bits_per_second"] == task["bits per second"]
    recent = [t for t in session.task.trials if t["end"] > 4000 - 3000]
    correct = sum(t["selected"] == t["target"] for t in recent)
    wrong = sum(t["selected"] is not None and t["selected"] != t["target"] for t in recent)
    assert last["recent_bits_per_second"] == pytest.approx(np.log2(15) * max(correct - wrong, 0) / 60)
    assert task["correct"] > 0
    ends = [f for f in frames if f["outcome"]]
    assert len(ends) == len(session.task.trials)
    assert [f["ended"] for f in ends] == [t["target"] for t in session.task.trials]


@pytest.mark.parametrize("bad", [{"type": "fault", "id": "nope", "on": True},
                                 {"type": "fault", "id": "delay", "on": "yes"},
                                 {"type": "decoder", "name": "lstm"}, {"type": "hardening"}, {"type": "teleport"}])
def test_bad_commands_are_refused_when_sent(calibration, bad):
    with pytest.raises(ValueError):
        Session(calibration).command(bad)


def test_refit_has_no_hardened_version(calibration):
    with pytest.raises(ValueError):
        Session(calibration, "kalman refit", hardened=True)
    with pytest.raises(ValueError):
        Session(calibration, "kalman refit").command({"type": "hardening", "on": True})
    session = Session(calibration, hardened=True)
    with pytest.raises(ValueError):
        session.command({"type": "decoder", "name": "kalman refit"})
    session.command({"type": "hardening", "on": False})
    session.command({"type": "decoder", "name": "kalman refit"})
    session.step()
    assert (session.decoder, session.hardened) == ("kalman refit", False)


def test_commands_that_change_nothing_are_not_logged(calibration):
    session = Session(calibration)
    session.command({"type": "decoder", "name": "wiener"})
    session.command({"type": "fault", "id": "delay", "on": False})
    session.command({"type": "hardening", "on": False})
    session.step()
    assert session.commands == []


def run_timeline(calibration, steps=400, commands=COMMANDS, every=70):
    timeline = Timeline(Session(calibration), every=every)
    frames = []
    for k in range(steps):
        if k in commands:
            timeline.command(commands[k])
        frames.append(timeline.step())
    return timeline, frames


def test_the_timeline_jumps_to_any_step_and_replays_it_exactly(calibration):
    timeline, frames = run_timeline(calibration)
    assert sorted(timeline.snapshots) == [0, 70, 140, 210, 280, 350]
    for step in (0, 1, 69, 70, 71, 150, 199, 200, 261, 399, 400):
        assert timeline.at(step).steps == step
        assert timeline.frames(step, min(step + 30, 400)) == frames[step : step + 30]
    assert timeline.frames(0, 400) == frames
    with pytest.raises(ValueError):
        timeline.at(401)


def test_looking_back_leaves_the_live_session_alone(calibration):
    timeline, frames = run_timeline(calibration, steps=200)
    timeline.frames(10, 150)
    timeline.at(120).step()
    _, more = run_timeline(calibration, steps=260)
    later = []
    for k in range(200, 260):
        if k in COMMANDS:
            timeline.command(COMMANDS[k])
        later.append(timeline.step())
    assert later == more[200:]


def test_rewinding_and_doing_something_else_forks_the_history(calibration):
    timeline, frames = run_timeline(calibration)
    timeline.rewind(180)
    assert timeline.session.steps == 180 and max(timeline.snapshots) <= 180
    assert [step for step, _ in timeline.session.commands] == [40, 90, 150]
    fork = {**{k: v for k, v in COMMANDS.items() if k < 180}, 185: {"type": "decoder", "name": "kalman refit"}}
    fork[183] = {"type": "hardening", "on": False}
    forked = []
    for k in range(180, 300):
        if k in fork:
            timeline.command(fork[k])
        forked.append(timeline.step())
    assert forked[:20] != frames[180:200]
    assert forked[5]["decoder"] == "kalman refit" and not forked[5]["hardened"]
    _, replayed = run_timeline(calibration, steps=300, commands=dict(timeline.session.commands))
    assert replayed[180:] == forked
    assert timeline.frames(0, 300)[180:] == forked


def test_preparing_fits_every_decoder_once_and_reports_its_offline_r2(calibration):
    offline = calibration.prepare()
    assert list(offline) == ["wiener", "wiener, hardened", "kalman", "kalman, hardened", "kalman refit"]
    assert all(-1 < r < 1 for r in offline.values())
    chains = dict(calibration._chains)
    assert calibration.prepare() == offline
    assert all(calibration._chains[k] is chains[k] for k in chains)


@pytest.mark.skipif(not mc_rtt.PATH.exists(), reason="needs the MC_RTT recording")
def test_the_live_engine_reproduces_the_published_closed_loop_results():
    loop = json.loads(Path("results/closed_loop.json").read_text())["grids"]["4x4"]
    refit = json.loads(Path("results/refit.json").read_text())["grids"]["4x4"]
    faults = json.loads(Path("results/loop_faults.json").read_text())["faults"]
    cal = Calibration(mc_rtt.fit_encoder(), seed=0, grid=4)
    checks = [("wiener", False, None, loop["Wiener, 200 ms history"]),
              ("kalman refit", False, None, refit["Kalman filter, ReFIT"]),
              ("wiener", True, "top-units", faults["top 10 units die"]["hardened"]),
              ("wiener", False, "delay", faults["100 ms added delay"]["plain"])]
    for decoder, hardened, fault, published in checks:
        session = Session(cal, decoder, hardened)
        if fault:
            session.command({"type": "fault", "id": fault, "on": True})
        for _ in range(15000):
            frame = session.step()
        assert frame["score"]["bits_per_second"] == published["bits per second by seed"][0]


def test_every_fault_label_is_the_name_the_fault_reports(calibration):
    rng = np.random.default_rng(0)
    assert list(FAULT_LABELS) == list(FAULTS)
    assert {key: FAULTS[key](calibration, calibration.n_units, rng).name for key in FAULTS} == FAULT_LABELS
