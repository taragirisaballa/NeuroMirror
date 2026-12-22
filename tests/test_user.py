import numpy as np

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
