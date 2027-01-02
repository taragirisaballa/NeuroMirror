import json
import threading

import numpy as np
import pytest

from neuromirror import probe, twin
from neuromirror.loop_faults import FAULT_LABELS, FAULTS, Fault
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
    real = np.savez_compressed

    def broken(f, **arrays):
        f.write(b"PK half a file")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez_compressed", broken)
    with pytest.raises(OSError, match="disk full"):
        fit.save(tmp_path / "twin.npz")
    monkeypatch.setattr(np, "savez_compressed", real)
    assert twin.TwinFit.load(tmp_path / "twin.npz").estimate(s) == fit.estimate(s)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["other.npz", "twin.npz"]
    monkeypatch.setitem(twin.PRIOR, "omega", (3.0, 14.0, "linear"))
    with pytest.raises(ValueError, match="different setting ranges"):
        twin.TwinFit.load(tmp_path / "twin.npz")


def test_a_report_is_written_whole_or_not_at_all(tmp_path, monkeypatch):
    path = tmp_path / "probe-1-twin.json"
    twin.write_json({"format": "x"}, path)
    real = type(path).write_text

    def broken(self, text):
        real(self, text[:len(text) // 2])
        raise OSError("disk full")

    monkeypatch.setattr(type(path), "write_text", broken)
    with pytest.raises(OSError, match="disk full"):
        twin.write_json({"format": "y", "more": list(range(50))}, path)
    monkeypatch.undo()
    assert json.loads(path.read_text()) == {"format": "x"} and [p.name for p in tmp_path.iterdir()] == [path.name]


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


CALIBRATIONS = {}


def calibration(grid=4):
    if grid not in CALIBRATIONS:
        cal = Calibration(tuned_encoder(), seed=0, grid=grid, seconds=60, held_out=20)
        cal.prepare()
        CALIBRATIONS[grid] = cal
    return CALIBRATIONS[grid]


def small_twin(folder, device=None):
    trials = probe.schedule(0, scale=0.2)
    fit = twin.TwinFit(trials, people=40, seed=0, workers=1, neighbors=5, device=device)
    fit.calibrate_check(people=8, games=3, workers=1)
    fit.save(folder / "trackpad.npz")
    return trials, fit


def test_a_twin_needs_the_whole_game_and_says_how_many_trials_a_pause_left_out(tmp_path):
    twin.use_calibrations({4: calibration()})
    trials, fit = small_twin(tmp_path)
    session = probe.play(twin.make_player(TYPICAL, 5), trials)
    first = session["outcomes"][0]["last"]
    half = {**session, "outcomes": session["outcomes"][:1], "steps": {k: v[:first] for k, v in session["steps"].items()}}
    with pytest.raises(ValueError, match="stops after 1 of its"):
        twin.report(fit, half, conditions=("wiener",), draws=3)
    result = twin.report(fit, {**session, "paused trials": [3, 4]}, conditions=("wiener",), draws=3)
    assert result["paused trials"] == 2 and result["trials"] == len(trials)
    from neuromirror.cli import twin_lines

    lines = twin_lines({**result, "training": {"players": 40}})
    assert f"2 of the game's {len(trials)} trials were interrupted by a pause and left out" in lines


def test_fit_session_saves_a_report_that_says_where_it_came_from_and_can_be_stopped(tmp_path):
    twin.use_calibrations({4: calibration()})
    trials, fit = small_twin(tmp_path, twin.DEVICES["trackpad"])
    probe.save(probe.play(twin.make_player(TYPICAL, 5, device=fit.device), trials), tmp_path / "probe-1.json")
    seen = []
    result, out = twin.fit_session(tmp_path / "probe-1.json", tmp_path / "trackpad.npz", conditions=("wiener",),
                                   draws=3, progress=lambda done, total: seen.append((done, total)))
    assert out == tmp_path / "probe-1-twin.json" and json.loads(out.read_text()) == json.loads(json.dumps(result))
    assert seen == [(k, 6) for k in range(1, 7)]
    assert result["session"] == {"path": str(tmp_path / "probe-1.json"), "sha256": twin.file_hash(tmp_path / "probe-1.json")}
    assert result["training"]["players"] == 40 and result["training"]["sha256"] == twin.file_hash(tmp_path / "trackpad.npz")
    assert result["calibration seed"] == 0 and result["made"] and result["paused trials"] == 0
    again = twin.report(twin.TwinFit.load(tmp_path / "trackpad.npz"), probe.load(tmp_path / "probe-1.json"),
                        conditions=("wiener",), draws=3)
    assert again["predictions"] == result["predictions"] and again["settings"] == result["settings"]
    stop = threading.Event()
    stop.set()
    with pytest.raises(twin.Cancelled):
        twin.fit_session(tmp_path / "probe-1.json", tmp_path / "trackpad.npz", out=tmp_path / "other.json",
                         conditions=("wiener",), draws=3, cancel=stop)
    assert not (tmp_path / "other.json").exists()
    with pytest.raises(OSError, match="twin train"):
        twin.fit_session(tmp_path / "probe-1.json", tmp_path / "missing.npz")
    with pytest.raises(ValueError, match="at least 2"):
        twin.fit_session(tmp_path / "probe-1.json", tmp_path / "trackpad.npz", draws=1)


@pytest.mark.parametrize("built_in", [True, False])
def test_stopping_the_workers_does_not_wait_for_them_to_start_or_finish(built_in):
    import time
    from concurrent.futures import ProcessPoolExecutor

    pool = ProcessPoolExecutor(2, initializer=time.sleep, initargs=(60,))
    if not built_in:
        pool.terminate_workers = None
    pool.submit(abs, -1)
    while not pool._processes:
        time.sleep(0.01)
    processes = list(pool._processes.values())
    started = time.monotonic()
    twin.stop_workers(pool)
    assert time.monotonic() - started < 10
    for process in processes:
        process.join(5)
        assert not process.is_alive()


def test_jobs_stop_between_sessions_when_cancelled_and_report_progress_in_order():
    twin.use_calibrations({4: calibration()})
    jobs = [(TYPICAL, "wiener", s, None, 2, twin.SimulatedUser, MAX_SPEED) for s in range(4)]
    seen, stop = [], threading.Event()

    def progress(done, total):
        seen.append((done, total))
        if done == 2:
            stop.set()

    with pytest.raises(twin.Cancelled):
        twin.run_jobs(jobs, progress=progress, cancel=stop)
    assert seen == [(1, 4), (2, 4)]
    assert twin.run_jobs(jobs) == [twin.condition_session(j) for j in jobs]


def push(test, speed=0.3):
    task, cursor = test.session.task, test.session.loop.cursor
    gap = task.targets[task.target_index] - cursor
    distance = np.hypot(*gap)
    move = gap / distance * speed * twin.DT if distance > 1e-4 else np.zeros(2)
    test.command({"type": "hand", "move": [float(move[0]), float(move[1])]})


def test_a_test_plays_exactly_the_setup_the_twin_predicted(tmp_path):
    for name, (decoder, grid, fault) in twin.CONDITIONS.items():
        cal = calibration(grid)
        test = twin.LiveTest(cal, name, tmp_path, seconds=1)
        session = test.session
        assert session.decoder == decoder and not session.hardened and session.driver == "human"
        assert session.task.n == grid and test.limit == 50
        made = fault(cal.n_units)
        if type(made) is Fault:
            assert session.faults.active == {}
        else:
            (key, (active, start)), = session.faults.active.items()
            assert FAULT_LABELS[key] == made.name and start == 0 and type(active) is type(made)
            assert session.faults.strengths == {key: FAULTS[key].default}
    dead = twin.LiveTest(calibration(), "wiener, 20% of units die", tmp_path).session.faults.active["random-units"][0]
    assert np.array_equal(dead.units, twin.dead_units(calibration().n_units).units)
    assert twin.LiveTest(calibration(), "kalman, 30% missed spikes", tmp_path).session.faults.active["missed-spikes"][0].fraction == 0.3
    assert twin.LiveTest(calibration(), "wiener, 100 ms added delay", tmp_path).session.faults.delay_steps == 5
    with pytest.raises(ValueError, match="8x8 grid"):
        twin.LiveTest(calibration(4), "wiener, 8x8 grid", tmp_path)
    with pytest.raises(ValueError, match="condition must be one of"):
        twin.LiveTest(calibration(), "wiener, very fast", tmp_path)
    with pytest.raises(ValueError, match="calibration seed 3"):
        twin.LiveTest(calibration(), "wiener", tmp_path,
                      prediction={"calibration seed": 3, "bits per second": 0.5, "low": 0, "high": 1})
    for broken in ({"calibration seed": 0, "low": 0, "high": 1}, {"calibration seed": 0, "bits per second": 0.5,
                   "low": 1, "high": 0}, {"bits per second": 0.5, "low": 0, "high": 1}, [0.5, 0, 1]):
        with pytest.raises(ValueError, match="a prediction needs"):
            twin.LiveTest(calibration(), "wiener", tmp_path, prediction=broken)


def test_a_test_runs_for_its_time_saves_its_score_and_can_be_replayed(tmp_path):
    prediction = {"report": "probe-1-twin.json", "calibration seed": 0, "bits per second": 0.5, "low": 0.0,
                  "high": 0.01}
    test = twin.LiveTest(calibration(), "wiener, 30% missed spikes", tmp_path, seconds=4, prediction=prediction)
    with pytest.raises(ValueError, match="only takes hand moves"):
        test.command({"type": "fault", "id": "delay", "on": True})
    with pytest.raises(ValueError, match="only takes hand moves"):
        test.command({"type": "decoder", "name": "kalman"})
    with pytest.raises(ValueError, match="hand needs move"):
        test.command({"type": "hand", "move": [5.0, 0.0]})
    test.command({"type": "hand", "move": [0.005, 0.0]})
    test.pause()
    test.resume()
    frame = test.step()
    assert test.session.commands == [] and test.paused_at == [] and frame["seconds left"] == pytest.approx(3.98)
    frames = [frame]
    while not test.done:
        push(test)
        if test.steps == 100:
            test.pause()
            test.command({"type": "hand", "move": [0.01, 0.01]})
            test.resume()
        frames.append(test.step())
    assert len(frames) == 200 and frames[-1]["done"] and frames[-1]["seconds left"] == 0.0
    assert test.paused_at == [100] and frames[-1]["saved"] == str(tmp_path / "test-1.json")
    with pytest.raises(RuntimeError, match="over"):
        test.step()
    result = json.loads((tmp_path / "test-1.json").read_text())
    score = test.session.task.score()
    assert result["score"] == json.loads(json.dumps(score)) and result["steps"] == 200 and result["seconds"] == 4.0
    assert result["condition"] == "wiener, 30% missed spikes" and result["decoder"] == "wiener" and result["grid"] == 4
    assert result["paused at"] == [100] and result["prediction"] == prediction
    assert result["inside range"] == (0.0 <= score["bits per second"] <= 0.01)
    assert len(result["hand"]) == 198 and all(step != 100 or move != [0.01, 0.01] for step, move in result["hand"])
    assert result["device"]["hand messages per second"] == pytest.approx(198 / 4.0)
    assert twin.check_test(result, calibration())
    edited = json.loads(json.dumps(result))
    edited["hand"][40][1][0] += 0.002
    with pytest.raises(ValueError, match="does not match"):
        twin.check_test(edited, calibration())
    edited = json.loads(json.dumps(result))
    edited["score"]["correct"] += 1
    with pytest.raises(ValueError, match="does not match"):
        twin.check_test(edited, calibration())
    with pytest.raises(ValueError, match="calibration seed"):
        twin.check_test({**result, "calibration seed": 2}, calibration())
    again = twin.LiveTest(calibration(), "wiener", tmp_path, seconds=0.1)
    while not again.done:
        again.step()
    assert again.saved == tmp_path / "test-2.json" and json.loads(again.saved.read_text())["inside range"] is None


def test_a_prediction_is_read_from_a_twin_report_for_one_condition(tmp_path):
    report = {"format": twin.REPORT, "made": "2026-12-31T10:00:00-05:00", "calibration seed": 0,
              "predictions": {"wiener": {"bits per second": 0.8, "low": 0.1, "high": 1.4}}}
    (tmp_path / "probe-1-twin.json").write_text(json.dumps(report))
    found = twin.prediction_for(tmp_path / "probe-1-twin.json", "wiener")
    assert found == {"report": str(tmp_path / "probe-1-twin.json"), "sha256": twin.file_hash(tmp_path / "probe-1-twin.json"),
                     "made": report["made"], "calibration seed": 0, "bits per second": 0.8, "low": 0.1, "high": 1.4}
    with pytest.raises(ValueError, match="no prediction"):
        twin.prediction_for(tmp_path / "probe-1-twin.json", "kalman")
    (tmp_path / "other.json").write_text(json.dumps({"format": "something"}))
    with pytest.raises(ValueError, match="not a twin report"):
        twin.prediction_for(tmp_path / "other.json", "wiener")
    del report["calibration seed"]
    (tmp_path / "probe-1-twin.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="which calibration seed"):
        twin.prediction_for(tmp_path / "probe-1-twin.json", "wiener")
    for broken, words in (([], "not a twin report"), ({**report, "calibration seed": 0, "predictions": []}, "no prediction"),
                          ({**report, "calibration seed": 0, "predictions": {"wiener": {"low": 0.1, "high": 1.4}}},
                           "broken prediction")):
        (tmp_path / "probe-1-twin.json").write_text(json.dumps(broken))
        with pytest.raises(ValueError, match=words):
            twin.prediction_for(tmp_path / "probe-1-twin.json", "wiener")


def test_the_library_lists_games_with_their_reports_and_tests_and_flags_unreadable_files(tmp_path):
    report = {"format": twin.REPORT, "predictions": {}}
    test = {"format": twin.TEST, "made": "x", "condition": "wiener", "seconds": 120.0,
            "score": {"bits per second": 0.4}, "prediction": None, "inside range": None, "paused at": [5, 9]}
    files = {"probe-1.json": "{}", "probe-1-twin.json": json.dumps(report), "probe-10.json": "{}",
             "probe-2.json": "{}", "probe-2-twin.json": "{broken", "probe-5-twin.json": json.dumps(report),
             "test-1.json": json.dumps(test), "test-2.json": json.dumps({"format": "nope"}), "notes.json": "{}"}
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    out = twin.library(tmp_path)
    assert [s["name"] for s in out["sessions"]] == ["probe-1", "probe-2", "probe-10"]
    assert out["sessions"][0]["report"] == {"path": str(tmp_path / "probe-1-twin.json"), **report}
    assert "can't read" in out["sessions"][1]["report"]["error"] and out["sessions"][2]["report"] is None
    assert [t["name"] for t in out["tests"]] == ["test-1", "test-2"]
    assert out["tests"][0]["paused"] == 2 and out["tests"][0]["score"] == {"bits per second": 0.4}
    assert "not a" in out["tests"][1]["error"]
    assert twin.library(tmp_path / "nothing here") == {"sessions": [], "tests": []}


def test_a_typing_test_plays_on_the_twins_keyboard_and_is_scored_in_characters(tmp_path):
    name = "wiener, typing on OPTI-II"
    with pytest.raises(ValueError, match="characters per minute, low and high"):
        twin.LiveTest(calibration(), name, tmp_path,
                      prediction={"calibration seed": 0, "bits per second": 0.5, "low": 0, "high": 1})
    test = twin.LiveTest(calibration(), name, tmp_path, seconds=20,
                         prediction={"calibration seed": 0, "characters per minute": 20, "low": 0, "high": 500})
    assert test.session.typing["layout"] == "opti-ii" and test.session.faults.active == {}
    while not test.done:
        push(test)
        frame = test.step()
    assert set(frame["typing"]) >= {"phrase", "typed"}
    result = json.loads((tmp_path / "test-1.json").read_text())
    assert result["inside range"] is True and result["score"]["selections"] > 0
    assert twin.check_test(result, calibration())
    with pytest.raises(ValueError, match="typed with"):
        twin.check_test({**result, "typing": {**result["typing"], "hold": 0.9}}, calibration())
    assert twin.library(tmp_path)["tests"][0]["score"]["characters per minute"] >= 0


def test_typing_sessions_use_the_hold_and_the_repeat_they_are_given():
    def score(**timing):
        player = twin.make_player(twin.draw(np.random.default_rng(5), 1)[0], 5)
        cal = Calibration(tuned_encoder(), seed=0, grid=4, seconds=60, held_out=20)
        return twin.run_session(player, cal, "wiener", 5, 60, typing={"layout": "opti-ii", **timing})

    usual = score()
    assert usual["selections"] > 0
    assert score(hold=0.2)["selections"] != usual["selections"] != score(repeat=0.1)["selections"]


def test_the_twin_predicts_typing_with_the_same_keyboard_the_test_uses():
    twin.use_calibrations({4: calibration()})
    person = {n: (twin.PRIOR[n][0] + twin.PRIOR[n][1]) / 2 for n in twin.NAMES}
    for name, (decoder, grid, typing) in twin.TYPING.items():
        cpm = twin.condition_session((person, name, 5, None, 60, twin.SimulatedUser, 0.44))
        direct = twin.bci_session(person, calibration(), decoder, 5, 60, limit=0.44, typing=typing)
        assert cpm == direct["characters per minute"] and direct["selections"] > 0
        assert twin.measure(name) == "characters per minute" and name not in twin.CONDITIONS
    assert twin.measure("wiener") == "bits per second" and set(twin.SETUPS) == {*twin.CONDITIONS, *twin.TYPING}


def test_the_printed_report_lists_typing_separately():
    from neuromirror.cli import twin_lines

    result = {"training": {"players": 5}, "training device": None, "settings": {}, "push limit": None,
              "model check": {"fits the model": True, "score": 1.0, "limit": 2.0},
              "predictions": {"wiener": {"bits per second": 1.5, "low": 1.0, "high": 2.0},
                              "wiener, typing on QWERTY": {"characters per minute": 21.0, "low": 9.0, "high": 30.0}}}
    lines = twin_lines(result)
    grid = lines.index("predicted bits/s in Drive mode (2 minute sessions):")
    typing = lines.index("predicted correct characters per minute, typing by brain (2 minutes):")
    assert "1.50" in lines[grid + 1] and "21.00" in lines[typing + 1] and grid < typing
