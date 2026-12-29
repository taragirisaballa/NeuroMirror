import json

import numpy as np
import pytest

from neuromirror import probe, twin
from neuromirror.simulator import MAX_SPEED, Calibration, HumanUser
from test_closed_loop import tuned_encoder

TYPICAL = {"reaction": 0.3, "reaction_sd": 0.05, "correction": 0.15, "delay": 0.12, "omega": 8.2, "zeta": 1.03,
           "aim": 0.15, "aim_tau": 0.2, "noise": 0.2, "tremor": 0.1, "max_speed": 0.44, "adapt": 15.0, "effort": 1.5}


def test_settings_map_to_and_from_the_unit_scale_and_delays_are_whole_steps():
    rng = np.random.default_rng(0)
    for person in twin.draw(rng, 200):
        for name, value in person.items():
            low, high, _ = twin.PRIOR[name]
            assert low - 1e-12 <= value <= high + 1e-12
            assert np.isclose(twin.from_unit(name, twin.to_unit(name, value)), value)
    delays = [p["delay"] for p in twin.draw(rng, 4000)]
    levels = np.round(np.array(delays) / twin.DT).astype(int)
    assert np.allclose(np.array(delays) / twin.DT, levels)
    counts = np.bincount(levels)[levels.min():]
    assert len(counts) == twin.levels("delay") and counts.min() > 0.7 * counts.mean()
    assert twin.from_unit("delay", 1.0) == pytest.approx(twin.PRIOR["delay"][1])


def test_a_person_becomes_the_simulated_user_settings():
    s = twin.settings(TYPICAL)
    assert s["stiffness"] == pytest.approx(8.2 ** 2) and s["damping"] == pytest.approx(2 * 1.03 * 8.2)
    assert s["effort"] == pytest.approx(1.5 * 0.44) and "omega" not in s and "zeta" not in s
    user = twin.make_user(TYPICAL, np.random.default_rng(0))
    assert user.adapt == 15.0 and user.correction == 0.15 and user.delay_steps == 6


def scripted(trials, respond):
    game = probe.ProbeGame(trials)
    while not game.done:
        game.step(respond(game))
    return game.session()


def toward(game, speed=0.2):
    gap = game.target - game.cursor
    distance = np.hypot(*gap)
    return np.zeros(2) if distance < 1e-3 else gap / distance * min(speed, distance / game.dt)


def test_reaction_time_is_read_from_when_the_hand_starts_moving():
    trials = [dict(t, block="baseline") for t in probe.schedule(1)[:8]]
    waits = [7, 12, 15, 9, 20, 11, 13, 10]

    def respond(game):
        return toward(game) if game.trial_steps >= waits[game.index] else np.zeros(2)

    rows = twin.trial_rows(scripted(trials, respond))
    assert [round(r["onset"] / twin.DT) for r in rows] == waits
    assert all(r["acquired"] for r in rows)
    summary = twin.summaries(scripted(trials, respond))
    assert summary["onset q0.5"] == pytest.approx(np.median(waits) * twin.DT)


def test_jump_responses_count_moves_that_correct_the_jump_as_positive():
    base = {"block": "baseline", "gain": 1.0, "rotation": 0.0, "lag": 0.0, "start": [0.0, 0.06],
            "target": [0.06 - 0.016, 0.06], "side": 1.0, "jumped target": None}
    trials = [dict(base, event="cursor jump"), dict(base, event="cursor jump", side=-1.0, start=None)]
    trials[1]["start"] = trials[0]["target"]
    trials[1]["target"] = [0.0, 0.06]
    rows = twin.trial_rows(scripted(trials, lambda g: toward(g, 0.1)))
    for r in rows:
        assert r["event"] == "cursor jump"
        assert abs(r["response"][0]) < 1e-9 and r["response"][1] > 0.02


def test_summaries_have_the_same_names_for_every_player_and_learning_bins_follow_the_blocks():
    trials = probe.schedule(0, scale=0.5)
    a = twin.summaries(probe.play(twin.make_user(TYPICAL, np.random.default_rng(1)), trials))
    b = twin.summaries(probe.play(twin.make_user({**TYPICAL, "adapt": 3.0}, np.random.default_rng(2)), trials))
    assert list(a) == list(b)
    for block, measures in twin.LEARNING.items():
        n = sum(t["block"] == block for t in trials)
        bins = -(-n // twin.BIN_TRIALS)
        mine = [k for k in a if k.startswith(f"{block} ") and k[len(block) + 1:].split(" trials ")[0] in
                (*measures, "timeouts")]
        assert sum("timeouts" in k for k in mine) == bins and len(mine) == bins * (len(measures) + 1)
    assert a["rotation signed initial error trials 1-5"] > 15
    assert a["rotation washout signed initial error trials 1-5"] < 0


def test_the_surprise_score_is_small_for_a_twin_and_big_for_someone_else():
    trials = probe.schedule(0, scale=0.5)
    games = [twin.summaries(probe.play(twin.make_user(TYPICAL, np.random.default_rng(s)), trials)) for s in range(8)]
    keys = tuple(games[0])
    same = twin.surprise(games[0], games[1:], keys)
    other = twin.summaries(probe.play(twin.make_user({**TYPICAL, "delay": 0.24, "omega": 4.5},
                                                     np.random.default_rng(99)), trials))
    different = twin.surprise(other, games[1:], keys)
    assert different["score"] > 5 * same["score"]
    assert len(different["worst"]) == 5 and abs(different["worst"][0][1]) >= abs(different["worst"][-1][1])


def test_a_small_fit_runs_and_gives_ranges_inside_the_prior():
    trials = probe.schedule(0, scale=0.3)
    fit = twin.TwinFit(trials, people=40, seed=0, workers=1, neighbors=5)
    s = twin.summaries(probe.play(twin.make_user(TYPICAL, np.random.default_rng(5)), trials))
    est = fit.estimate(s)
    for name, (low, high, _) in twin.PRIOR.items():
        e = est[name]
        assert low - 1e-12 <= e["low"] <= e["high"] <= high + 1e-12
        assert low - 1e-12 <= e["estimate"] <= high + 1e-12
    assert sum(est[n]["high"] > est[n]["low"] for n in twin.NAMES) >= len(twin.NAMES) - 1
    draws = fit.draws(s, 5, seed=1)
    assert len({tuple(d.values()) for d in draws}) == 5
    assert len(draws) == 5 and draws == fit.draws(s, 5, seed=1) and set(draws[0]) == set(twin.NAMES)


def test_a_bci_session_runs_a_person_through_the_simulated_implant():
    cal = Calibration(tuned_encoder(), seed=0, grid=4, seconds=60, held_out=20)
    a = twin.bci_session(TYPICAL, cal, "wiener", seed=3, seconds=20)
    b = twin.bci_session(TYPICAL, cal, "wiener", seed=3, seconds=20)
    assert a == b and a["seconds"] == pytest.approx(20) and a["trials"] > 0


def test_a_device_reports_whole_pixels_at_its_own_rate_and_sometimes_shows_a_stale_cursor():
    class Steady:
        dt, last_estimate = twin.DT, None

        def __init__(self):
            self.seen = []

        def step(self, cursor, target, bounds=None):
            self.seen.append(np.array(cursor))
            return np.array([0.0311, -0.0123])

    user = Steady()
    device = twin.Device(user, rate=60.0, pixel=0.0005, stale=0.3, rng=np.random.default_rng(0))
    commands = np.array([device.step(np.array([k * 1.0, 0.0]), None) for k in range(300)])
    moves = commands * twin.DT / 0.0005
    assert np.allclose(moves, np.round(moves))
    total = commands.sum(axis=0) * twin.DT
    assert np.allclose(total, [0.0311, -0.0123] * np.array(300 * twin.DT), atol=0.0005 + 0.0311 / 60)
    shown = np.array([s[0] for s in user.seen])
    stale = np.mean(shown != np.arange(300))
    assert 0.2 < stale < 0.4 and np.all(shown <= np.arange(300))
    fast = twin.Device(Steady(), rate=1000.0, pixel=1e-9, stale=0.0, rng=np.random.default_rng(0))
    assert np.allclose([fast.step(np.zeros(2), None) for _ in range(5)], [0.0311, -0.0123], atol=1e-6)


def test_a_fit_can_be_limited_to_some_settings_and_players_can_go_through_a_device():
    trials = probe.schedule(0, scale=0.2)
    names = tuple(n for n in twin.NAMES if n not in ("share", "lapse"))
    device = {"rate": 60.0, "pixel": 0.12 / 720, "stale": 0.2}
    fit = twin.TwinFit(trials, people=30, seed=0, workers=1, neighbors=5, names=names, device=device)
    assert fit.names == names and all(set(p) == set(names) for p in fit.people)
    s = twin.summaries(probe.play(twin.make_player(TYPICAL, 3, device=device), trials))
    assert set(fit.estimate(s)) == set(names) and set(fit.draws(s, 3)[0]) == set(names)
    assert isinstance(twin.make_player(TYPICAL, 3, device=device), twin.Device)
    a = twin.summaries(probe.play(twin.make_player(TYPICAL, 3, device=device), trials))
    assert a == s


def test_the_slow_cursor_block_reads_how_hard_a_person_can_push():
    trials = [t for t in probe.schedule(0) if t["block"] == "slow cursor"][:10]
    for limit, (max_speed, effort) in ((0.2, (0.2, 1.0)), (0.9, (0.45, 2.0))):
        person = {**TYPICAL, "max_speed": max_speed, "effort": effort, "adapt": 2.0}
        s = twin.summaries(probe.play(twin.make_user(person, np.random.default_rng(4)), trials))
        assert s["slow cursor peak hand speed 100 ms trials 6-10"] == pytest.approx(limit, rel=1e-3)
        assert s["slow cursor timeouts trials 6-10"] == 0.0


def test_peak_hand_speed_over_100_ms_smooths_a_one_step_spike():
    trials = [dict(t, block="baseline") for t in probe.schedule(1)[:1]]

    def respond(game):
        push = toward(game, 0.1)
        return push * 10 if game.trial_steps == 10 else push

    row = twin.trial_rows(scripted(trials, respond))[0]
    assert row["peak hand speed"] == pytest.approx(1.0)
    assert row["peak hand speed 100 ms"] == pytest.approx((4 * 0.1 + 1.0) / 5)


def test_the_hand_limit_in_bci_sessions_matches_drive_mode():
    class Fast:
        dt, last_estimate = twin.DT, np.zeros(2)

        def __init__(self, velocity):
            self.velocity = np.array(velocity)

        def step(self, cursor, target, bounds=None):
            return self.velocity

    human = HumanUser()
    human.move(np.array([0.9, 1.2]) * twin.DT)
    assert np.allclose(twin.HandLimit(Fast([0.9, 1.2])).step(None, None), human.step(np.zeros(2), None))
    assert np.hypot(*twin.HandLimit(Fast([0.9, 1.2])).step(None, None)) == pytest.approx(MAX_SPEED)
    assert np.array_equal(twin.HandLimit(Fast([0.1, 0.2])).step(None, None), [0.1, 0.2])
    cal = Calibration(tuned_encoder(), seed=0, grid=4, seconds=60, held_out=20)
    strong = {**TYPICAL, "max_speed": 0.8, "effort": 3.0}
    assert twin.bci_session(strong, cal, "wiener", 3, 20) != twin.bci_session(strong, cal, "wiener", 3, 20, limit=None)


def test_a_trained_twin_saves_and_loads_to_the_same_answers(tmp_path, monkeypatch):
    trials = probe.schedule(0, scale=0.2)
    people, found = twin.training_players(trials, 30, seed=0, workers=1)
    fit = twin.TwinFit.from_players(trials, people, found, neighbors=5)
    s = twin.summaries(probe.play(twin.make_user(TYPICAL, np.random.default_rng(5)), trials))
    assert fit.estimate(s) == twin.TwinFit(trials, people=30, seed=0, workers=1, neighbors=5).estimate(s)
    fit.surprise_limit = 4.2
    fit.save(tmp_path / "twin.npz")
    back = twin.TwinFit.load(tmp_path / "twin.npz")
    assert back.estimate(s) == fit.estimate(s) and back.draws(s, 5, seed=1) == fit.draws(s, 5, seed=1)
    assert back.trials == trials and back.keys == fit.keys and back.people == people and back.surprise_limit == 4.2
    np.savez(tmp_path / "other.npz", people=np.zeros((1, 1)), summaries=np.zeros((1, 1)),
             meta=np.array(json.dumps({"format": "something else"})))
    with pytest.raises(ValueError, match="not a twin training file"):
        twin.TwinFit.load(tmp_path / "other.npz")
    monkeypatch.setitem(twin.PRIOR, "omega", (3.0, 14.0, "linear"))
    with pytest.raises(ValueError, match="different setting ranges"):
        twin.TwinFit.load(tmp_path / "twin.npz")


def test_every_condition_builds_its_fault_and_the_same_units_die_each_time():
    for name, (decoder, grid, fault) in twin.CONDITIONS.items():
        assert decoder in ("wiener", "kalman") and grid in (4, 8) and fault(130) is not None
    a, b = twin.dead_units(130), twin.dead_units(130)
    assert np.array_equal(a.units, b.units) and len(set(a.units)) == 26
    assert twin.CONDITIONS["wiener, 100 ms added delay"][2](130).delay_steps == 5
    assert twin.CONDITIONS["kalman, 30% missed spikes"][2](130).fraction == 0.3


def test_predict_gives_each_condition_a_mean_from_the_twin_and_a_range_from_its_draws():
    cal = Calibration(tuned_encoder(), seed=0, grid=4, seconds=60, held_out=20)
    twin.use_calibrations({4: cal})
    trials = probe.schedule(0, scale=0.2)
    fit = twin.TwinFit(trials, people=30, seed=0, workers=1, neighbors=5)
    s = twin.summaries(probe.play(twin.make_user(TYPICAL, np.random.default_rng(5)), trials))
    conditions = ("wiener", "wiener, 30% missed spikes")
    out = twin.predict(fit, s, conditions=conditions, draws=4, sessions=2, seconds=15)
    assert tuple(out) == conditions
    for r in out.values():
        assert len(r["sessions"]) == 2 and len(r["draws"]) == 4
        assert r["bits per second"] == pytest.approx(np.mean(r["sessions"])) and r["low"] <= r["high"]
    assert out == twin.predict(fit, s, conditions=conditions, draws=4, sessions=2, seconds=15)
    direct = twin.bci_session(fit.person(s), cal, "wiener", twin.seed_of(0, 1, 0, 1), 15, device=fit.device)
    assert out["wiener"]["sessions"][1] == direct["bits per second"]
    point = twin.predict(fit, s, conditions=conditions, draws=0, sessions=2, seconds=15)
    assert point["wiener"]["sessions"] == out["wiener"]["sessions"] and point["wiener"]["low"] is None


def test_the_model_check_cutoff_comes_from_held_out_training_people():
    trials = probe.schedule(0, scale=0.2)
    fit = twin.TwinFit(trials, people=40, seed=0, workers=1, neighbors=5)
    s = twin.summaries(probe.play(twin.make_user(TYPICAL, np.random.default_rng(5)), trials))
    with pytest.raises(ValueError, match="no model check"):
        fit.check(s)
    limit = fit.calibrate_check(people=8, games=3, workers=1)
    assert fit.surprise_limit == limit > 0
    assert limit == twin.TwinFit(trials, people=40, seed=0, workers=1, neighbors=5).calibrate_check(8, 3, workers=1)
    result = fit.check(s, games=3, workers=1)
    assert result["limit"] == limit and len(result["worst"]) == 5
    assert result["fits the model"] == (result["score"] <= limit)
    strange = {k: v * 3 + 1 for k, v in s.items()}
    assert not fit.check(strange, games=3, workers=1)["fits the model"]


def test_trials_interrupted_by_a_pause_are_left_out_of_the_measurements():
    trials = [dict(t, block="gain", gain=1.0) for t in probe.schedule(2)[:5]]

    def respond(game):
        return np.zeros(2) if game.index == 1 else toward(game)

    session = scripted(trials, respond)
    plain = twin.summaries(session)
    assert plain["gain timeouts trials 1-5"] == pytest.approx(0.2)
    paused = twin.summaries({**session, "paused trials": [1]})
    assert paused["gain timeouts trials 1-5"] == 0.0 and set(paused) == set(plain)
    rows = twin.trial_rows({**session, "paused trials": [1]})
    assert [r["paused"] for r in rows] == [False, True, False, False, False]
    assert paused["gain acquire trials 1-5"] == pytest.approx(
        np.median([r["acquire"] for i, r in enumerate(rows) if i != 1]))


def test_a_twin_report_has_settings_a_model_check_and_predictions_and_refuses_another_game():
    from neuromirror.cli import twin_lines

    cal = Calibration(tuned_encoder(), seed=0, grid=4, seconds=60, held_out=20)
    twin.use_calibrations({4: cal})
    trials = probe.schedule(0, scale=0.2)
    fit = twin.TwinFit(trials, people=40, seed=0, workers=1, neighbors=5, device=twin.DEVICES["trackpad"])
    fit.calibrate_check(people=8, games=3, workers=1)
    session = probe.play(twin.make_player(TYPICAL, 5, device=fit.device), trials)
    result = twin.report(fit, session, conditions=("wiener",), draws=3)
    assert result["format"] == twin.REPORT and set(result["settings"]) == set(twin.NAMES)
    low, high = result["push limit"]["low"], result["push limit"]["high"]
    assert low <= result["push limit"]["estimate"] <= high
    assert set(result["model check"]) == {"score", "worst", "limit", "fits the model"}
    assert set(result["predictions"]) == {"wiener"} and result["predictions"]["wiener"]["low"] is not None
    result["training"] = {"players": 40}
    lines = twin_lines(result)
    assert "through a simulated trackpad" in lines[0] and any("push limit" in line for line in lines)
    assert sum(line.startswith("  wiener") for line in lines) == 1
    other = probe.play(twin.make_player(TYPICAL, 5), probe.schedule(1, scale=0.2))
    with pytest.raises(ValueError, match="different probe game"):
        twin.report(fit, other, conditions=("wiener",), draws=3)
