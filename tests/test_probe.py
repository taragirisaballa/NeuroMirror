import json

import numpy as np
import pytest

from neuromirror import probe
from neuromirror.simulator import user_params
from neuromirror.user import SimulatedUser


def trial(**changes):
    base = {"block": "test", "gain": 1.0, "rotation": 0.0, "lag": 0.0, "start": [0.0, 0.06],
            "target": [0.04, 0.06], "event": None, "side": 1.0, "jumped target": None}
    return {**base, **changes}


def test_schedule_is_repeatable_inside_the_screen_and_has_the_planned_blocks():
    trials = probe.schedule(3)
    assert trials == probe.schedule(3) and trials != probe.schedule(4)
    blocks = [t["block"] for t in trials]
    for name, count, _ in probe.BLOCKS:
        assert blocks.count(name) == count
    assert len(probe.schedule(3, scale=2.0)) == 2 * len(trials)
    for t in trials:
        start, target = np.array(t["start"]), np.array(t["target"])
        assert probe.inside_screen(target)
        assert probe.REACH_M[0] - 1e-12 <= np.hypot(*(target - start)) <= probe.REACH_M[1] + 1e-12
        if t["event"] == "target jump":
            moved = np.array(t["jumped target"])
            assert probe.inside_screen(moved)
            assert np.allclose(moved - start, probe.rotation(t["side"] * probe.TARGET_JUMP_DEG) @ (target - start))
        else:
            assert t["jumped target"] is None
    for a, b in zip(trials, trials[1:]):
        assert b["start"] == (a["jumped target"] or a["target"])
    baseline = [t for t in trials if t["block"] == "baseline"]
    assert sum(t["event"] == "cursor jump" for t in baseline) == round(60 * probe.JUMP_SHARE)
    assert sum(t["event"] == "target jump" for t in baseline) <= round(60 * probe.JUMP_SHARE)
    assert all(t["event"] is None for t in trials if t["block"] != "baseline")
    assert {t["gain"] for t in trials if t["block"] == "gain"} == {0.6}
    assert {t["rotation"] for t in trials if t["block"] == "rotation"} == {30.0}
    assert {t["lag"] for t in trials if t["block"] == "lag"} == {0.1}


@pytest.mark.parametrize("gain, degrees, lag", [(1.0, 0.0, 0.0), (0.6, 0.0, 0.0), (1.0, 30.0, 0.0),
                                                (1.3, -45.0, 0.1)])
def test_the_cursor_moves_by_the_trial_gain_rotation_and_lag(gain, degrees, lag):
    game = probe.ProbeGame([trial(gain=gain, rotation=degrees, lag=lag, target=[0.05, 0.11])])
    rng = np.random.default_rng(0)
    commands = rng.normal(0, 0.05, size=(40, 2))
    steps = int(round(lag / probe.DT))
    for command in commands:
        game.step(command)
    applied = np.array(game.log["applied"])
    expected = np.vstack([np.zeros((steps, 2)), commands[:len(commands) - steps]]) @ (gain * probe.rotation(degrees)).T
    assert np.allclose(applied, expected)
    cursor = np.array(game.log["cursor"])
    assert np.allclose(np.diff(cursor, axis=0), probe.DT * applied[:-1])


def test_lag_history_carries_across_trials_and_a_shorter_lag_takes_effect_at_once():
    trials = [trial(lag=0.1, target=[0.05, 0.11]), trial(lag=0.0, target=[-0.05, 0.01])]
    game = probe.ProbeGame(trials, dt=probe.DT)
    game.timeout_steps = 3
    commands = [np.array([0.01 * (i + 1), 0.0]) for i in range(6)]
    for c in commands:
        game.step(c)
    applied = np.array(game.log["applied"])[:, 0]
    assert np.allclose(applied, [0, 0, 0, 0.04, 0.05, 0.06])


def test_a_target_jump_waits_for_movement_onset_and_never_comes_before_100_ms():
    jumped = [0.0, 0.10]
    game = probe.ProbeGame([trial(event="target jump", **{"jumped target": jumped})])
    fast = np.array([0.2, 0.0])
    for _ in range(game.earliest):
        game.step(fast)
    assert game.earliest == 5 and game.jump_step is None and np.allclose(game.target, [0.04, 0.06])
    game.step(fast)
    assert game.jump_step == 5 and np.allclose(game.target, jumped)
    assert game.log["event"] == [0, 0, 0, 0, 0, 1]
    assert np.allclose(game.log["target"][-1], [0.04, 0.06])
    game.step(np.zeros(2))
    assert np.allclose(game.log["target"][-1], jumped)


def test_a_slow_start_delays_the_target_jump_until_speed_passes_onset():
    game = probe.ProbeGame([trial(event="target jump", **{"jumped target": [0.0, 0.10]})])
    for _ in range(10):
        game.step(np.array([0.9 * probe.ONSET_SPEED, 0.0]))
    assert game.jump_step is None
    game.step(np.array([1.1 * probe.ONSET_SPEED, 0.0]))
    assert game.jump_step == 10


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_a_cursor_jump_comes_a_third_of_the_way_and_goes_sideways(side):
    game = probe.ProbeGame([trial(event="cursor jump", side=side)])
    push = np.array([0.1, 0.0])
    while game.jump_step is None:
        before = game.cursor.copy()
        game.step(push)
    after = game.cursor
    assert before[0] + probe.DT * 0.1 >= probe.CURSOR_JUMP_AT * 0.04 > before[0]
    assert np.isclose(after[1] - 0.06, side * probe.CURSOR_JUMP_M)
    assert game.log["event"][-1] == 2 and sum(game.log["event"]) == 2
    for _ in range(20):
        game.step(push)
    assert sum(game.log["event"]) == 2


def test_hold_and_timeout_end_trials_and_the_next_reach_starts_from_the_cursor():
    trials = [trial(target=[0.0, 0.06]), trial(target=[0.05, 0.11])]
    game = probe.ProbeGame(trials)
    for _ in range(game.hold_steps - 1):
        game.step(np.zeros(2))
    assert game.index == 0
    game.step(np.zeros(2))
    assert game.index == 1 and game.outcomes[0] == {"first": 0, "last": game.hold_steps, "acquired": True,
                                                    "jump step": None}
    assert np.allclose(game.reach_start, [0.0, 0.06])
    for _ in range(game.timeout_steps):
        game.step(np.zeros(2))
    assert game.done and game.outcomes[1]["acquired"] is False
    assert game.outcomes[1]["last"] - game.outcomes[1]["first"] == game.timeout_steps
    with pytest.raises(RuntimeError):
        game.step(np.zeros(2))


def test_the_cursor_stays_on_the_screen_and_bad_commands_count_as_still():
    game = probe.ProbeGame([trial(target=[0.05, 0.11])])
    game.step(np.array([np.nan, 1.0]))
    game.step(np.array([1.0]))
    assert np.allclose(game.log["command"], 0) and np.allclose(game.cursor, [0.0, 0.06])
    for _ in range(100):
        game.step(np.array([5.0, -5.0]))
    assert np.allclose(game.cursor, [0.06, 0.0])


def test_check_accepts_a_real_session_and_refuses_any_edit(tmp_path):
    user = SimulatedUser(dt=probe.DT, rng=np.random.default_rng(0), adapt=15.0, **user_params())
    trials = probe.schedule(0, scale=0.3)
    session = probe.play(user, trials, device={"input": "simulated"})
    assert len(session["outcomes"]) == len(trials) and all(o["acquired"] for o in session["outcomes"])
    path = tmp_path / "probe.json"
    probe.save(session, path)
    assert probe.load(path) == json.loads(json.dumps(session))
    for key in ("cursor", "target", "applied"):
        bad = json.loads(json.dumps(session))
        bad["steps"][key][50][0] += 1e-6
        with pytest.raises(ValueError, match=key):
            probe.check(bad)
    bad = json.loads(json.dumps(session))
    bad["outcomes"][2]["acquired"] = False
    with pytest.raises(ValueError, match="outcomes"):
        probe.check(bad)
    bad = json.loads(json.dumps(session))
    bad["format"] = "something else"
    with pytest.raises(ValueError, match="format"):
        probe.check(bad)
    bad = json.loads(json.dumps(session))
    bad["steps"]["command"][10][1] += 0.01
    with pytest.raises(ValueError):
        probe.check(bad)


def test_every_jump_in_a_played_game_lands_on_its_planned_trial():
    user = SimulatedUser(dt=probe.DT, rng=np.random.default_rng(1), adapt=15.0, **user_params())
    trials = probe.schedule(5)
    session = probe.play(user, trials)
    steps = probe.arrays(session)
    for t, o in zip(trials, session["outcomes"]):
        if t["event"] is None:
            assert o["jump step"] is None
        else:
            assert o["first"] <= o["jump step"] < o["last"]
            assert steps["event"][o["jump step"]] == probe.EVENTS.index(t["event"])
    assert np.count_nonzero(steps["event"]) == sum(o["jump step"] is not None for o in session["outcomes"])


def test_a_reach_is_measured_from_where_the_cursor_really_is_not_the_planned_start():
    trials = [trial(target=[0.05, 0.11]), trial(start=[0.05, 0.11], target=[0.05, 0.07], event="cursor jump")]
    game = probe.ProbeGame(trials)
    for _ in range(game.timeout_steps):
        game.step(np.array([0.0, -0.1]))
    assert game.index == 1 and np.allclose(game.reach_start, game.cursor) and game.cursor[1] < 0.01
    while game.jump_step is None and not game.done:
        game.step(np.array([0.0, 0.1]))
    assert game.jump_step is not None
    assert (game.log["cursor"][-1][1] - game.reach_start[1]) >= probe.CURSOR_JUMP_AT * np.hypot(
        *(np.array(trials[1]["target"]) - game.reach_start)) - probe.DT * 0.1 - 1e-12


def test_a_cursor_jump_at_the_edge_stays_on_the_screen():
    game = probe.ProbeGame([trial(start=[0.0, 0.115], target=[0.04, 0.115], event="cursor jump", side=1.0)])
    while game.jump_step is None:
        game.step(np.array([0.1, 0.0]))
    assert np.isclose(game.cursor[1], 0.12)
