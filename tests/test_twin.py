import numpy as np
import pytest

from neuromirror import probe, twin
from neuromirror.simulator import Calibration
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
