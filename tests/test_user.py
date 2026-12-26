import numpy as np
import pytest

from neuromirror.tasks import TargetTask, grid_targets, hand_control, random_sequence, reach_metrics
from neuromirror.user import SimulatedUser


def quiet_user(**kwargs):
    return SimulatedUser(noise=0.0, rng=np.random.default_rng(0), **kwargs)


def test_grid_matches_the_mc_rtt_target_positions():
    targets = grid_targets()
    np.testing.assert_allclose(np.unique(targets[:, 0]), np.arange(-0.0525, 0.0526, 0.015), atol=1e-12)
    np.testing.assert_allclose(np.unique(targets[:, 1]), np.arange(0.0075, 0.1126, 0.015), atol=1e-12)


def test_random_sequence_never_repeats_a_target_back_to_back():
    seq = random_sequence(grid_targets(), 500, np.random.default_rng(1))
    assert not np.any(np.all(seq[1:] == seq[:-1], axis=1))
    assert len(np.unique(seq, axis=0)) == 64


def test_forward_model_knows_where_the_cursor_is_when_the_decoder_is_perfect():
    user = quiet_user(delay=0.12)
    cursor, target = np.zeros(2), np.array([0.05, 0.03])
    for _ in range(40):
        user.cursors.append(cursor.copy())
        estimate = user.estimate()
        user.cursors.pop()
        np.testing.assert_allclose(estimate, cursor, atol=1e-12)
        cursor = cursor + user.dt * user.step(cursor, target)


def test_reaches_stop_on_target_and_the_task_counts_them():
    seq = random_sequence(grid_targets(), 10, np.random.default_rng(2))
    task = TargetTask(seq)
    log = hand_control(quiet_user(), task, start=(0.0, 0.06), max_steps=2000)
    assert task.done
    assert len(task.acquired) == 10
    assert np.hypot(*(log["cursor"][-1] - seq[-1])) < 0.0075


def test_nothing_happens_until_the_user_has_seen_the_new_target():
    user = quiet_user(reaction=0.2)
    here, there = np.array([0.0, 0.06]), np.array([0.045, 0.06])
    for _ in range(20):
        user.step(here, here)
    wait = user.reaction_steps()
    assert wait == 10
    moves = [np.hypot(*user.step(here, there)) for _ in range(wait + 2)]
    assert max(moves[:wait]) < 1e-12
    assert moves[wait] > 0


def test_feedback_corrects_a_biased_decoder():
    seq = random_sequence(grid_targets(), 6, np.random.default_rng(3))
    task, user = TargetTask(seq), quiet_user()
    cursor, bias = np.array([0.0, 0.06]), np.array([0.03, -0.02])
    for _ in range(3000):
        if task.done:
            break
        cursor = cursor + user.dt * (user.step(cursor, task.target) + bias)
        task.step(cursor)
    assert task.done


def test_hold_resets_when_the_cursor_leaves():
    task = TargetTask([[0.0, 0.0], [0.03, 0.0]], hold=0.1, dt=0.02)
    for _ in range(4):
        task.step([0.0, 0.0])
    task.step([0.02, 0.0])
    assert task.index == 0
    for _ in range(5):
        task.step([0.0, 0.0])
    assert task.index == 1 and task.acquired == [10]


def test_reach_metrics_on_a_known_path():
    dt = 0.02
    target = np.array([[0.0, 0.0]] * 5 + [[0.03, 0.0]] * 30 + [[0.0, 0.0]] * 2)
    x = np.concatenate([np.zeros(10), np.linspace(0, 0.03, 11)[1:], np.full(17, 0.03)])
    cursor = np.column_stack([x, np.zeros(len(x))])
    velocity = np.vstack([np.zeros((1, 2)), np.diff(cursor, axis=0) / dt])
    m = reach_metrics(cursor, velocity, target, dt)
    assert len(m["distance"]) == 1
    np.testing.assert_allclose(m["distance"], [0.03])
    np.testing.assert_allclose(m["onset"], [5 * dt])
    np.testing.assert_allclose(m["path efficiency"], [1.0])
    np.testing.assert_allclose(m["peak speed"], [0.003 / dt])
    np.testing.assert_allclose(m["interval"], [30 * dt])
    np.testing.assert_allclose(m["acquire"], [12 * dt])
    np.testing.assert_allclose(m["hold path"], [0.006], atol=1e-12)
    np.testing.assert_allclose(m["initial error"], [0.0], atol=1e-9)


def test_initial_error_is_the_angle_of_the_first_movement():
    dt = 0.02
    target = np.array([[0.0, 0.0]] * 2 + [[0.03, 0.0]] * 20 + [[0.0, 0.0]] * 2)
    path = np.zeros((24, 2))
    path[2:] = np.arange(22)[:, None] * np.array([0.002, 0.002])
    velocity = np.vstack([np.zeros((1, 2)), np.diff(path, axis=0) / dt])
    expected = 45.0 + np.degrees(np.arctan(0.002 / 0.028))
    np.testing.assert_allclose(reach_metrics(path, velocity, target, dt)["initial error"], [expected])


def test_reaction_times_vary_around_the_typical_value():
    user = SimulatedUser(reaction=0.25, reaction_sd=0.05, rng=np.random.default_rng(4))
    draws = np.array([user.reaction_steps() for _ in range(4000)]) * user.dt
    assert abs(draws.mean() - 0.25) < 0.005
    assert abs(draws.std() - 0.05) < 0.005


def test_tremor_keeps_the_cursor_moving_during_a_hold():
    still, shaky = quiet_user(), SimulatedUser(tremor=0.5, noise=0.0, rng=np.random.default_rng(5))
    for user in (still, shaky):
        cursor = np.array([0.0, 0.06])
        path = 0.0
        for _ in range(50):
            step = user.dt * user.step(cursor, (0.0, 0.06))
            cursor, path = cursor + step, path + np.hypot(*step)
        user.path = path
    assert still.path == 0.0
    assert shaky.path > 0.001


def test_aim_errors_bend_the_first_movement_but_the_user_still_gets_there():
    seq = random_sequence(grid_targets(), 40, np.random.default_rng(6))
    errors = {}
    for aim in (0.0, 0.3):
        user = SimulatedUser(aim=aim, aim_tau=0.2, rng=np.random.default_rng(7))
        task = TargetTask(seq)
        log = hand_control(user, task, start=(0.0, 0.06), max_steps=8000)
        assert task.done
        errors[aim] = np.nanmedian(reach_metrics(log["cursor"], log["velocity"], log["target"], user.dt)["initial error"])
    assert errors[0.0] < 1.0
    assert errors[0.3] > 5.0


def test_grid_cells_tile_the_grid_and_nothing_outside_it():
    from neuromirror.tasks import GridTask
    task = GridTask([0])
    for i, t in enumerate(task.targets):
        assert task.locate(t) == i
        assert task.locate(t + 0.0074) == i
    assert task.locate(task.targets[0] - 0.008) is None
    assert task.locate(task.targets[63] + 0.008) is None


def test_holding_on_a_wrong_square_counts_as_a_wrong_selection():
    from neuromirror.tasks import GridTask
    task = GridTask([0, 5], hold=0.1, dt=0.02)
    for _ in range(5):
        task.step(task.targets[1])
    for _ in range(5):
        task.step(task.targets[5])
    assert [t["selected"] for t in task.trials] == [1, 5]
    s = task.score()
    assert (s["correct"], s["wrong"]) == (1, 1)
    assert s["bits per second"] == 0.0


def test_timeouts_end_the_trial_without_a_selection():
    from neuromirror.tasks import GridTask
    task = GridTask([3, 4], hold=0.1, timeout=0.2, dt=0.02)
    for _ in range(10):
        task.step((1.0, 1.0))
    assert task.trials[0]["selected"] is None and task.score()["timed out"] == 1


def test_bitrate_follows_the_achieved_bitrate_formula():
    from neuromirror.tasks import bitrate
    assert bitrate(64, 10, 2, 8.0) == np.log2(63) * 8 / 8.0
    assert bitrate(64, 2, 5, 8.0) == 0.0


def test_pushing_against_a_stuck_cursor_never_passes_the_speed_limit():
    capped = SimulatedUser(max_speed=0.44, rng=np.random.default_rng(8))
    free = SimulatedUser(rng=np.random.default_rng(8))
    for user in (capped, free):
        user.top = max(np.hypot(*user.step((0.0, 0.06), (0.05, 0.1))) for _ in range(200))
    assert capped.top <= 0.44 + 1e-12
    assert free.top > 0.5


def test_a_square_cannot_be_selected_again_until_the_cursor_leaves_it():
    from neuromirror.tasks import GridTask
    task = GridTask([0, 5, 6], hold=0.1, dt=0.02)
    for _ in range(5):
        task.step(task.targets[0])
    for _ in range(20):
        task.step(task.targets[0])
    assert len(task.trials) == 1
    task.step(task.targets[1])
    for _ in range(5):
        task.step(task.targets[0])
    assert [t["selected"] for t in task.trials] == [0, 0]


WEAK = np.array([[0.21, 0.03], [0.05, 0.39]])
FITTED = {"stiffness": 67.0, "damping": 16.9, "reaction": 0.236, "reaction_sd": 0.041, "aim": 0.25, "aim_tau": 0.218,
          "noise": 0.3, "tremor": 0.5, "max_speed": 0.44}


def adapting(seed=0, **kwargs):
    return SimulatedUser(rng=np.random.default_rng(seed), adapt=15.0, **{**FITTED, **kwargs})


def drive(user, gain, bias=(0.0, 0.0), delay=0, seconds=120.0, change=None, seed=0):
    from neuromirror.tasks import GridTask, grid_sequence
    task = GridTask(grid_sequence(seed, 4, 3000), n=4, spacing=0.03, dt=user.dt)
    cursor, past, sent = np.array([0.0, 0.06]), [], []
    for t in range(int(seconds / user.dt)):
        if change is not None and t == change[0]:
            gain = change[1]
        u = user.step(cursor, task.target, bounds=task.bounds)
        sent.append(u)
        past.append(gain @ u + np.asarray(bias))
        moved = past[-1 - delay] if len(past) > delay else np.zeros(2)
        cursor = np.clip(cursor + user.dt * moved, *task.bounds)
        task.step(cursor)
    return task, np.array(sent)


def test_an_adapting_user_learns_a_weak_lopsided_decoder_and_does_better():
    user = adapting()
    task, _ = drive(user, WEAK)
    plain, _ = drive(SimulatedUser(rng=np.random.default_rng(0), **FITTED), WEAK)
    np.testing.assert_allclose(user.gain, WEAK, atol=0.02)
    np.testing.assert_allclose(user.bias, 0.0, atol=0.001)
    assert user.lag == 0
    assert task.score()["bits per second"] > plain.score()["bits per second"] + 1.0


def test_it_learns_a_rotation_a_bias_and_a_delay():
    turn = np.array([[np.cos(0.6), -np.sin(0.6)], [np.sin(0.6), np.cos(0.6)]])
    user = adapting()
    drive(user, turn, bias=(0.01, -0.005), delay=5)
    np.testing.assert_allclose(user.gain, turn, atol=0.05)
    np.testing.assert_allclose(user.bias, [0.01, -0.005], atol=0.002)
    assert user.belief()["lag_s"] == pytest.approx(0.1)


def test_with_a_perfect_decoder_its_belief_stays_where_it_started():
    user = adapting()
    task, _ = drive(user, np.eye(2))
    np.testing.assert_allclose(user.gain, np.eye(2), atol=0.01)
    np.testing.assert_allclose(user.bias, 0.0, atol=0.001)
    assert user.lag == 0


def test_it_follows_a_decoder_that_gets_weaker_mid_session():
    user = adapting()
    drive(user, WEAK, seconds=150, change=(3000, WEAK / 2))
    np.testing.assert_allclose(user.gain, WEAK / 2, atol=0.02)


def test_pushes_never_pass_the_effort_cap_and_a_dead_decoder_breaks_nothing():
    for gain, effort in ((WEAK, 0.24), (np.zeros((2, 2)), 0.44)):
        user = adapting(effort=effort)
        _, sent = drive(user, gain, seconds=60)
        assert np.all(np.isfinite(sent)) and np.all(np.isfinite(user.model))
        assert np.hypot(*sent.T).max() <= effort + 1e-12
    assert np.hypot(*sent[-500:].T).min() > 0.43


def test_a_wall_stops_learning_only_along_the_blocked_axis():
    user = adapting(noise=0.0, tremor=0.0)
    bounds = (np.array([-0.06, 0.0]), np.array([0.06, 0.12]))
    cursor, target = np.array([-0.06, 0.06]), np.array([-0.1, 0.1])
    for t in range(4500):
        u = user.step(cursor, target if t % 200 < 100 else np.array([-0.1, 0.02]), bounds=bounds)
        cursor = np.clip(cursor + user.dt * np.array([0.0, 0.5 * u[1]]), *bounds)
    np.testing.assert_allclose(user.model[0], [1.0, 0.0, 0.0])
    assert user.gain[1, 1] == pytest.approx(0.5, abs=0.02)


def test_nonfinite_cursors_never_get_into_what_it_learned():
    user = adapting()
    drive(user, WEAK, seconds=20)
    before = user.model.copy()
    user.step([np.nan, 0.06], [0.0, 0.06])
    for _ in range(40):
        user.step([0.0, 0.06], [0.0, 0.06])
    assert np.all(np.isfinite(user.model)) and np.all(np.isfinite(user.zz)) and np.all(np.isfinite(user.vz))
    np.testing.assert_allclose(user.model, before, atol=0.01)


def test_reset_keeps_what_it_learned():
    user = adapting()
    drive(user, WEAK, seconds=60)
    learned, lag = user.model.copy(), user.lag
    user.reset()
    np.testing.assert_array_equal(user.model, learned)
    assert user.lag == lag and user.velocity.tolist() == [0.0, 0.0]


def test_learning_uses_no_random_numbers_so_both_users_see_the_same_noise():
    plain = SimulatedUser(rng=np.random.default_rng(4), **FITTED)
    learner = adapting(seed=4)
    rng = np.random.default_rng(5)
    path = 0.06 + np.cumsum(rng.normal(0, 0.002, size=(1500, 2)), axis=0)
    targets = np.repeat(rng.uniform(0.0, 0.12, size=(15, 2)), 100, axis=0)
    for cursor, target in zip(path, targets):
        plain.step(cursor, target)
        learner.step(cursor, target)
    assert learner.history and np.any(learner.model != learner.prior)
    assert plain.rng.bit_generator.state == learner.rng.bit_generator.state
    assert plain.belief() is None and set(learner.belief()) == {"gain", "bias", "lag_s"}


def test_a_target_that_moves_mid_reach_gets_the_faster_correction_time():
    start, first, second = np.array([0.0, 0.06]), np.array([0.04, 0.06]), np.array([0.04, 0.10])
    user = quiet_user(reaction=0.3, correction=0.12, delay=0.0)
    for _ in range(20):
        user.step(start, start)
    for _ in range(30):
        user.step(start, first)
    assert np.hypot(*(user.goal - first)) == 0
    pushes = []
    for _ in range(12):
        pushes.append(user.step(start, second).copy())
    assert np.allclose(user.goal, second) and user.pending is None
    toward = [p[1] for p in pushes]
    assert max(abs(v) for v in toward[:5]) < 1e-12 < toward[6]


def test_a_new_target_after_arriving_still_gets_the_ordinary_reaction_time():
    here, there = np.array([0.0, 0.06]), np.array([0.045, 0.06])
    for correction in (None, 0.06):
        user = quiet_user(reaction=0.2, correction=correction)
        for _ in range(20):
            user.step(here, here)
        moves = [np.hypot(*user.step(here, there)) for _ in range(12)]
        assert max(moves[:10]) < 1e-12 < moves[10]


def test_the_correction_time_keeps_the_reaction_spread_and_draws_the_same_random_numbers():
    a = SimulatedUser(reaction=0.3, reaction_sd=0.06, rng=np.random.default_rng(4))
    b = SimulatedUser(reaction=0.3, reaction_sd=0.06, correction=0.15, rng=np.random.default_rng(4))
    slow = np.array([a.reaction_steps() for _ in range(4000)]) * a.dt
    fast = np.array([b.reaction_steps(0.15) for _ in range(4000)]) * b.dt
    assert abs(slow.mean() - 0.3) < 0.005 and abs(fast.mean() - 0.15) < 0.005
    assert abs(slow.std() / slow.mean() - fast.std() / fast.mean()) < 0.03
    assert a.rng.random() == b.rng.random()


def test_a_user_that_uses_half_of_what_it_learns_pushes_halfway_between():
    full = SimulatedUser(adapt=10.0, rng=np.random.default_rng(0))
    half = SimulatedUser(adapt=10.0, share=0.5, rng=np.random.default_rng(0))
    learned = np.array([[0.4, 0.1, 0.02], [-0.1, 0.6, -0.01]])
    full.model, half.model = learned.copy(), learned.copy()
    assert np.allclose(full.gain, learned[:, :2]) and np.allclose(full.bias, learned[:, 2])
    assert np.allclose(half.gain, (np.eye(2) + learned[:, :2]) / 2) and np.allclose(half.bias, learned[:, 2] / 2)
    assert np.allclose(SimulatedUser(share=0.5).gain, np.eye(2))


def test_lapses_add_a_pause_to_some_reactions_and_none_means_no_extra_random_numbers():
    zero = SimulatedUser(reaction=0.3, reaction_sd=0.05, lapse=0.0, rng=np.random.default_rng(1))
    rng, shape = np.random.default_rng(1), (0.3 / 0.05) ** 2
    expected = [int(round(rng.gamma(shape, 0.3 / shape) / zero.dt)) for _ in range(50)]
    assert [zero.reaction_steps() for _ in range(50)] == expected
    assert zero.rng.random() == rng.random()
    lapsing = SimulatedUser(reaction=0.3, reaction_sd=0.0, lapse=0.25, rng=np.random.default_rng(2))
    waits = np.array([lapsing.reaction_steps() for _ in range(4000)]) * lapsing.dt
    paused = waits > 0.3 + 1e-9
    assert abs(paused.mean() - 0.25) < 0.03
    assert waits[paused].min() >= 0.3 + 0.5 - 1e-9 and waits[paused].max() <= 0.3 + 1.5 + 1e-9
    assert waits[paused].max() > 0.3 + 1.4 and abs(waits[paused].mean() - 0.3 - 1.0) < 0.05
    assert np.allclose(waits[~paused], 0.3)
