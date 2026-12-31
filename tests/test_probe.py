import json

import numpy as np
import pytest

from neuromirror import probe
from neuromirror.simulator import MAX_SPEED, user_params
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
        assert np.hypot(*(target - start)) >= probe.MIN_REACH_M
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
    assert sum(t["event"] == "target jump" for t in baseline) == round(60 * probe.JUMP_SHARE)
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
    assert len(session["outcomes"]) == len(trials) and sum(o["acquired"] for o in session["outcomes"]) > 0.9 * len(trials)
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


def test_the_default_game_ends_with_a_slow_cursor_block_and_the_older_game_is_its_first_part():
    trials = probe.schedule(3)
    slow = [t for t in trials if t["block"] == "slow cursor"]
    assert len(slow) == 40 and trials[-40:] == slow and {t["gain"] for t in slow} == {0.15}
    assert {t["hand limit"] for t in trials} == {MAX_SPEED}
    older = probe.schedule(3, blocks=probe.BLOCKS[:8])
    assert len(older) == 255 and older == trials[:255]
    assert {t["hand limit"] for t in probe.schedule(3, hand_limit=None)} == {None}


def test_the_hand_limit_caps_the_cursor_like_drive_mode_but_the_log_keeps_the_real_hand():
    fast, slow = np.array([0.6, 0.8]), np.array([0.1, -0.2])
    game = probe.ProbeGame([trial(**{"hand limit": 0.44}, target=[0.05, 0.11])])
    for command in (fast, slow, fast):
        game.step(command)
    assert np.allclose(game.log["command"], [fast, slow, fast])
    applied = np.array(game.log["applied"])
    assert np.allclose(applied[[0, 2]], fast * 0.44) and np.allclose(applied[1], slow)
    free = probe.ProbeGame([trial(target=[0.05, 0.11])])
    free.step(fast)
    assert np.allclose(free.log["applied"][0], fast)
    session = game.session()
    assert probe.check(session)
    session["trials"][0]["hand limit"] = None
    with pytest.raises(ValueError, match="does not match its commands"):
        probe.check(session)


def short_game():
    return [trial(block="baseline", start=[0.0, 0.06], target=[0.03, 0.06]),
            trial(block="baseline", start=[0.03, 0.06], target=[0.03, 0.09])]


def drive(live, speed=0.2, steps=400):
    frames = []
    while not live.done and len(frames) < steps:
        gap = live.game.target - live.game.cursor
        distance = np.hypot(*gap)
        if distance > 1e-4:
            live.command({"type": "hand", "move": list(gap / distance * min(speed, distance / probe.DT) * probe.DT)})
        frames.append(live.step())
    return frames


def test_a_live_probe_turns_hand_moves_into_the_game_and_saves_the_finished_session(tmp_path):
    live = probe.LiveProbe(short_game(), tmp_path)
    live.command({"type": "hand", "move": [0.001, 0.0]})
    live.command({"type": "hand", "move": [0.0005, 0.0]})
    first = live.step()
    assert np.allclose(live.game.log["command"][0], [0.0015 / probe.DT, 0.0])
    assert first["step"] == 1 and first["trial"] == 1 and first["trials"] == 2 and first["saved"] is None
    assert first["target"] == [0.03, 0.06] and first["event"] is None and first["outcome"] is None
    frames = drive(live)
    assert live.done and frames[-1]["done"] and frames[-1]["target"] is None
    assert [f["outcome"] for f in frames if f["outcome"]] == ["acquired", "acquired"]
    assert frames[-1]["saved"] == str(tmp_path / "probe-1.json")
    session = probe.load(tmp_path / "probe-1.json")
    assert session["paused trials"] == [] and session["device"]["input"] == "live"
    assert session["device"]["hand messages per second"] > 0 and session["device"]["median move m"] > 0
    with pytest.raises(RuntimeError, match="over"):
        live.step()
    again = probe.LiveProbe(short_game(), tmp_path)
    drive(again)
    assert again.saved == tmp_path / "probe-2.json"


def test_a_live_probe_takes_only_hand_moves_and_marks_trials_interrupted_by_a_pause(tmp_path):
    live = probe.LiveProbe(short_game(), tmp_path)
    with pytest.raises(ValueError, match="only takes hand moves"):
        live.command({"type": "fault", "id": "delay", "on": True})
    with pytest.raises(ValueError, match="hand needs move"):
        live.command({"type": "hand", "move": [float("nan"), 0.0]})
    live.pause()
    assert live.paused_trials == set()
    live.step()
    live.command({"type": "hand", "move": [0.01, 0.0]})
    live.pause()
    live.resume()
    live.step()
    assert live.paused_trials == {0} and np.allclose(live.game.log["command"][1], 0.0)
    drive(live)
    assert probe.load(live.saved)["paused trials"] == [0]


def test_a_pause_right_as_a_trial_starts_marks_it_since_its_target_is_already_showing(tmp_path):
    live = probe.LiveProbe(short_game(), tmp_path)
    while True:
        frame = drive(live, steps=1)[0]
        if frame["outcome"]:
            break
    assert not frame["done"] and frame["trial"] == 2 and live.game.trial_steps == 0
    assert frame["target"] == list(short_game()[1]["target"])
    live.pause()
    assert live.paused_trials == {1}


def test_check_refuses_a_log_that_runs_past_the_game_bad_paused_trials_and_a_broken_file(tmp_path):
    live = probe.LiveProbe(short_game(), tmp_path)
    drive(live)
    session = json.loads(json.dumps(live.session()))
    assert probe.check(session) and probe.complete(session)
    longer = json.loads(json.dumps(session))
    for key in ("cursor", "target", "command", "applied"):
        longer["steps"][key].append([0.0, 0.0])
    longer["steps"]["trial"].append(2)
    longer["steps"]["event"].append(0)
    with pytest.raises(ValueError, match="goes on after its game ended"):
        probe.check(longer)
    for paused in ([2], [-1], [True], ["0"], 0):
        with pytest.raises(ValueError, match="paused trials"):
            probe.check({**session, "paused trials": paused})
    assert probe.check({**session, "paused trials": [1]})
    broken = {k: v for k, v in session.items() if k != "outcomes"}
    with pytest.raises(ValueError, match="not a complete probe session file"):
        probe.check(broken)
    with pytest.raises(ValueError, match="not a probe session"):
        probe.check([1, 2])
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(ValueError):
        probe.load(tmp_path / "bad.json")
    half = {**session, "outcomes": session["outcomes"][:1]}
    first = half["outcomes"][0]["last"]
    half["steps"] = {k: v[:first] for k, v in session["steps"].items()}
    assert probe.check(half) and not probe.complete(half)


def test_moves_sent_while_paused_neither_move_the_cursor_nor_count_as_input(tmp_path):
    live = probe.LiveProbe(short_game(), tmp_path)
    for _ in range(5):
        live.command({"type": "hand", "move": [0.002, 0.0]})
    live.resume()
    live.step()
    assert np.allclose(live.game.log["command"][0], 0.0) and live.messages == 0 and live.sizes == []
    live.command({"type": "hand", "move": [0.001, 0.0]})
    live.command({"type": "hand", "move": [0.0, 0.0]})
    live.step()
    assert np.allclose(live.game.log["command"][1], [0.001 / probe.DT, 0.0])
    assert live.messages == 2 and live.sizes == [0.001]


def test_a_failed_save_is_reported_and_can_be_tried_again(tmp_path):
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the folder should be")
    live = probe.LiveProbe(short_game(), blocked)
    with pytest.raises(ValueError, match="isn't over"):
        live.save()
    frames = drive(live)
    assert frames[-1]["done"] and frames[-1]["saved"] is None and "could not save" in frames[-1]["save error"]
    assert live.save() is None and live.save_error
    blocked.unlink()
    assert live.save() == blocked / "probe-1.json" and live.save_error is None
    assert probe.load(blocked / "probe-1.json") == json.loads(json.dumps(live.session()))
    assert live.save() == blocked / "probe-1.json" and len(list(blocked.iterdir())) == 1


def test_any_failure_while_saving_is_reported_instead_of_stopping_the_game(tmp_path, monkeypatch):
    def broken(session, path):
        raise TypeError("not serializable")

    monkeypatch.setattr(probe, "save", broken)
    live = probe.LiveProbe(short_game(), tmp_path)
    frames = drive(live)
    assert frames[-1]["done"] and frames[-1]["saved"] is None and "not serializable" in frames[-1]["save error"]


def test_a_save_writes_the_whole_file_or_nothing(tmp_path, monkeypatch):
    path = tmp_path / "probe-1.json"
    probe.save({"format": "x"}, path)

    real = type(path).write_text

    def broken(self, text):
        real(self, text[:len(text) // 2])
        raise OSError("disk full")

    monkeypatch.setattr(type(path), "write_text", broken)
    with pytest.raises(OSError, match="disk full"):
        probe.save({"format": "y"}, path)
    monkeypatch.undo()
    assert json.loads(path.read_text()) == {"format": "x"} and sorted(p.name for p in tmp_path.iterdir()) == [path.name]


def test_new_sessions_are_numbered_after_the_highest_game_and_ignore_other_files(tmp_path):
    assert probe.next_path(tmp_path) == tmp_path / "probe-1.json"
    for name in ("probe-1.json", "probe-7.json", "probe-1-twin.json", "probe-x.json", "probe-12.json.part",
                 "test-3.json", "other.json"):
        (tmp_path / name).write_text("{}")
    assert probe.next_path(tmp_path) == tmp_path / "probe-8.json"
    assert probe.next_path(tmp_path, "test") == tmp_path / "test-4.json"
    assert probe.number_of(tmp_path / "probe-7.json", "probe") == 7
    assert probe.number_of(tmp_path / "probe-7-twin.json", "probe") is None
