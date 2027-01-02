import json
from pathlib import Path

import numpy as np
import pytest

from neuromirror import mc_rtt
from neuromirror.loop_faults import FAULT_LABELS, FAULTS
from neuromirror.simulator import Calibration, Session, Timeline, advance, rebuild
from test_closed_loop import tuned_encoder
from test_electrodes import array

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


@pytest.fixture(scope="module", params=["neurons", "array"])
def either(request, calibration):
    if request.param == "neurons":
        return calibration
    return Calibration(array(), seed=0, grid=4, seconds=60, held_out=20, neurons="crossings")


def faults_for(calibration):
    return {key: spec for key, spec in FAULTS.items() if calibration.has_array or not spec.needs_array}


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


@pytest.mark.parametrize("bad", [{"type": "fault", "id": "nope", "on": True}, {"type": "fault", "id": ["delay"], "on": True},
                                 {"type": "fault", "id": "delay", "on": "yes"},
                                 {"type": "decoder", "name": "lstm"}, {"type": "hardening"}, {"type": "teleport"},
                                 {"type": "driver", "name": "robot"}, {"type": "hand", "move": [0.1, 0.2, 0.3]},
                                 {"type": "hand", "move": [float("nan"), 0.0]}, {"type": "hand", "move": [2.0, 0.0]},
                                 {"type": "hand", "move": [True, 0.0]}, {"type": "hand", "move": "left"}, [1, 2]])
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


def test_every_fault_is_named_with_its_strength(either):
    assert list(FAULT_LABELS) == list(FAULTS)
    session = Session(either)
    for key in faults_for(either):
        session.command({"type": "fault", "id": key, "on": True})
    session.step()
    assert {key: fault.name for key, (fault, _) in session.faults.active.items()} == {
        key: FAULT_LABELS[key] for key in faults_for(either)}
    assert FAULT_LABELS["missed-spikes"] == "30% missed spikes" and FAULT_LABELS["delay"] == "100 ms added delay"
    session.command({"type": "fault", "id": "missed-spikes", "on": True, "strength": 0.65})
    session.step()
    assert session.faults.active["missed-spikes"][0].name == "65% missed spikes"


def test_leaving_the_strength_out_is_the_same_as_giving_the_default(either):
    for key, spec in faults_for(either).items():
        bare = {"type": "fault", "id": key, "on": True}
        _, a = drive(either, steps=120, commands={10: bare})
        _, b = drive(either, steps=120, commands={10: {**bare, "strength": spec.default}})
        drop = lambda frames: [{k: v for k, v in f.items() if k != "commands"} for f in frames]
        assert drop(a) == drop(b), key


def test_moving_sliders_mid_session_rebuilds_and_rewinds_exactly(either):
    commands, step = {}, 10
    for key, spec in faults_for(either).items():
        whole = spec.unit in ("units", "pairs")
        other = spec.low + 0.7 * (spec.high - spec.low)
        for command in ({"on": True}, {"on": True, "strength": round(other) if whole else other}):
            commands[step] = {"type": "fault", "id": key, **command}
            step += 8
    for key in list(faults_for(either))[::2]:
        commands[step] = {"type": "fault", "id": key, "on": False}
        step += 5
    original, frames = drive(either, steps=450, commands=commands)
    assert [s for s, _ in original.commands] == sorted(commands)
    _, again = drive(either, steps=450, commands=dict(original.commands))
    assert again == frames
    timeline = Timeline(Session(either), every=60)
    for k in range(450):
        if k in commands:
            timeline.command(commands[k])
        timeline.step()
    assert timeline.frames(200, 450) == frames[200:]
    timeline.rewind(155)
    assert timeline.step() == frames[155]
    json.dumps(frames)


def test_frames_say_how_strong_each_fault_is_and_since_when(calibration):
    _, frames = drive(calibration, steps=1600, commands={
        20: {"type": "fault", "id": "tuning-drift", "on": True, "strength": 30},
        50: {"type": "fault", "id": "delay", "on": True}, 60: {"type": "fault", "id": "tuning-drift", "on": True, "strength": 60},
        70: {"type": "fault", "id": "delay", "on": False}})
    assert frames[19]["fault_levels"] == {}
    assert frames[55]["fault_levels"]["delay"] == {"strength": 100, "since": 50, "level": 1.0}
    assert frames[55]["fault_levels"]["tuning-drift"]["strength"] == 30
    drift = frames[1519]["fault_levels"]
    assert list(drift) == frames[1519]["faults"] == ["tuning-drift"]
    assert drift["tuning-drift"] == {"strength": 60, "since": 20, "level": pytest.approx(0.5)}


def test_cursor_faults_change_what_moves_the_cursor_not_what_was_decoded(calibration):
    _, frames = drive(calibration, steps=60, commands={
        20: {"type": "fault", "id": "cursor-gain", "on": True, "strength": 0.5},
        40: {"type": "fault", "id": "cursor-turn", "on": True, "strength": 90}})
    for k, f in enumerate(frames):
        x, y = f["decoded"]
        expected = [x, y] if k < 20 else [0.5 * x, 0.5 * y] if k < 40 else [-0.5 * y, 0.5 * x]
        np.testing.assert_allclose(f["applied"], expected, atol=1e-12)
        if 0 < k and max(abs(frames[k]["cursor"][0]), abs(frames[k]["cursor"][1] - 0.06)) < 0.059:
            np.testing.assert_allclose(np.subtract(f["cursor"], frames[k - 1]["cursor"]), 0.02 * np.array(f["applied"]),
                                       atol=1e-12)


def test_a_user_fault_leaves_when_it_is_switched_off_and_never_touches_a_person(calibration):
    session = Session(calibration)
    fresh = (session.simulated.stiffness, session.simulated.lapse)
    session.command({"type": "fault", "id": "distracted-user", "on": True, "strength": 0.8})
    session.command({"type": "fault", "id": "tired-user", "on": True})
    advance(session, 3000, [])
    assert session.simulated.lapse == pytest.approx(0.8) and session.simulated.stiffness < 0.8 * fresh[0]
    session.command({"type": "driver", "name": "human"})
    session.command({"type": "fault", "id": "tired-user", "on": False})
    session.command({"type": "fault", "id": "distracted-user", "on": False})
    frame = session.step()
    assert frame["driver"] == "human" and frame["faults"] == []
    session.command({"type": "driver", "name": "simulated"})
    session.step()
    assert (session.simulated.stiffness, session.simulated.lapse) == fresh


def toward(frame, targets, speed=0.3):
    error = np.asarray(targets[frame["target"]]) - frame["cursor"]
    distance = np.hypot(*error)
    return list(error / distance * min(speed, 8 * distance) * 0.02) if distance > 0 else [0.0, 0.0]


def test_a_human_driver_sets_the_intention_from_hand_moves_capped_at_the_fastest_real_speed(calibration):
    session = Session(calibration, driver="human")
    first = session.step()
    assert first["driver"] == "human" and first["intended"] == [0.0, 0.0] and first["aim"] is None
    session.command({"type": "hand", "move": [0.001, 0.0]})
    session.command({"type": "hand", "move": [0.0005, -0.001]})
    second = session.step()
    assert second["intended"] == pytest.approx([0.075, -0.05])
    assert second["believed"] == first["cursor"]
    assert session.commands == [(1, {"type": "hand", "move": [0.0015, -0.001]})]
    assert second["commands"] == []
    session.command({"type": "hand", "move": [0.05, 0.0]})
    assert np.hypot(*session.step()["intended"]) == pytest.approx(0.44)
    assert session.step()["intended"] == [0.0, 0.0]


def test_hand_moves_do_nothing_while_the_simulated_user_drives(calibration):
    _, plain = drive(calibration, steps=50, commands={})
    session = Session(calibration)
    frames = []
    for k in range(50):
        session.command({"type": "hand", "move": [0.01, 0.01]})
        frames.append(session.step())
    assert frames == plain and session.commands == []


def test_a_scripted_human_can_take_over_and_hand_back_and_it_all_replays_exactly(calibration):
    targets = Session(calibration).task.targets
    timeline = Timeline(Session(calibration), every=40)
    frames = [timeline.step()]
    for k in range(1, 400):
        if k == 30:
            timeline.command({"type": "driver", "name": "human"})
        if 30 <= k < 330:
            timeline.command({"type": "hand", "move": toward(frames[-1], targets)})
        if k == 330:
            timeline.command({"type": "driver", "name": "simulated"})
        frames.append(timeline.step())
    assert [f["driver"] for f in frames[29:32]] == ["simulated", "human", "human"]
    assert frames[330]["driver"] == "simulated" and frames[330]["aim"] is not None
    log = timeline.session.commands
    assert sum(c["type"] == "hand" for _, c in log) == 300
    assert [f for f in frames if f["commands"]] == [frames[30], frames[330]]
    assert all(snap.commands == [] for snap in timeline.snapshots.values())
    assert timeline.frames(0, 400) == frames
    replay = Session(calibration)
    assert advance(replay, 400, log) == frames
    timeline.rewind(200)
    assert timeline.session.commands == [(k, c) for k, c in log if k < 200]
    assert timeline.at(200).step() != frames[200]
    timeline.command(next(c for k, c in log if k == 200))
    assert timeline.step() == frames[200]


def test_a_scripted_human_selects_targets(calibration):
    session = Session(calibration, driver="human")
    targets = session.task.targets
    frame = session.step()
    for _ in range(3000):
        session.command({"type": "hand", "move": toward(frame, targets)})
        frame = session.step()
    assert frame["score"]["correct"] > 10 and frame["score"]["correct"] > 2 * frame["score"]["wrong"]


def test_an_adapting_session_replays_exactly_from_its_log_its_timeline_and_a_rewind(calibration):
    session, frames = drive(calibration, adapting=True)
    assert frames[0]["belief"] == {"gain": [[1.0, 0.0], [0.0, 1.0]], "bias": [0.0, 0.0], "lag_s": 0.0}
    assert frames[-1]["belief"]["gain"] != frames[0]["belief"]["gain"]
    assert all(f["belief"] is None for f in drive(calibration, steps=5, commands={})[1])
    _, again = drive(calibration, commands=dict(session.commands), adapting=True)
    assert again == frames
    assert rebuild(calibration, "wiener", False, session.commands, 250, adapting=True).step() == frames[250]
    timeline = Timeline(Session(calibration, adapting=True), every=70)
    live = []
    for k in range(400):
        if k in COMMANDS:
            timeline.command(COMMANDS[k])
        live.append(timeline.step())
    assert live == frames and timeline.frames(0, 400) == frames
    timeline.rewind(100)
    assert [timeline.step() for _ in range(50)] == frames[100:150]


def test_the_belief_belongs_to_the_simulated_user_and_survives_a_human_turn(calibration):
    session = Session(calibration, adapting=True)
    targets = session.task.targets
    frames = [session.step() for _ in range(300)]
    learned = frames[-1]["belief"]
    session.command({"type": "driver", "name": "human"})
    frame = session.step()
    assert frame["belief"] is None
    for _ in range(100):
        session.command({"type": "hand", "move": toward(frame, targets)})
        frame = session.step()
    session.command({"type": "driver", "name": "simulated"})
    assert session.step()["belief"] == learned
    with pytest.raises(ValueError, match="adapting"):
        Session(calibration, adapting="yes")
