import numpy as np

from neuromirror.closed_loop import NAMES, ClosedLoop
from neuromirror.encoding import EncodingModel
from neuromirror.kinematics import WienerFilter
from neuromirror.tasks import GridTask, grid_targets, random_sequence
from neuromirror.user import SimulatedUser

START = (0.0, 0.06)


def tuned_encoder(units=60, seed=0):
    rng = np.random.default_rng(seed)
    model = EncodingModel(names=("vx", "vy", "speed", "px", "py"))
    model.mean = np.array([0.0, 0.0, 0.1, 0.0, 0.06])
    model.scale = np.array([0.1, 0.1, 0.1, 0.04, 0.04])
    angle = rng.uniform(0, 2 * np.pi, units)
    model.weights = np.vstack([np.cos(angle), np.sin(angle), rng.uniform(0, 0.5, units),
                               rng.normal(0, 0.1, units), rng.normal(0, 0.1, units), np.full(units, np.log(0.3))])
    model.gains, model.persistence = np.zeros((units, 0)), np.zeros(0)
    model.ceiling = np.full(units, 50)
    return model


def sequence(count, seed):
    return [int(i) for i in random_sequence(np.arange(64)[:, None], count, np.random.default_rng(seed))[:, 0]]


def user(seed):
    return SimulatedUser(reaction=0.25, rng=np.random.default_rng(seed))


def calibrate(encoder, seconds=240, seed=1):
    loop = ClosedLoop(user(seed), encoder.live(np.random.default_rng(seed)), GridTask(sequence(1000, seed)), START)
    log = loop.run(int(seconds / 0.02))
    return WienerFilter(history=5, alpha=1.0).fit([log["counts"]], [log["intended"]])


def test_without_a_decoder_the_cursor_follows_the_intention():
    loop = ClosedLoop(user(2), tuned_encoder().live(np.random.default_rng(2)), GridTask(sequence(10, 2)), START)
    log = loop.run(5000)
    assert loop.task.done and loop.task.score()["correct"] == 10
    np.testing.assert_allclose(np.diff(log["cursor"], axis=0), log["intended"][:-1] * 0.02, atol=1e-12)
    assert log["counts"].shape == (len(log["cursor"]), 60)


def test_a_calibrated_decoder_drives_the_cursor_to_targets():
    encoder = tuned_encoder()
    decoder = calibrate(encoder)
    loop = ClosedLoop(user(3), encoder.live(np.random.default_rng(3)), GridTask(sequence(30, 3)), START,
                      decoder=decoder.live())
    loop.run(int(180 / 0.02))
    score = loop.task.score()
    assert score["correct"] >= 20
    assert score["bits per second"] > 1.0


def test_a_frozen_cursor_on_the_grid_selects_its_square_once_then_times_out():
    class Frozen:
        def step(self, counts):
            return np.zeros(2)
    task = GridTask(sequence(5, 6))
    task.sequence = [t if t != task.locate(START) else (t + 1) % 64 for t in task.sequence]
    loop = ClosedLoop(user(6), tuned_encoder().live(np.random.default_rng(6)), task, START, decoder=Frozen())
    loop.run(int(30 / 0.02))
    score = task.score()
    assert (score["wrong"], score["timed out"], score["correct"]) == (1, 2, 0)
    assert score["bits per second"] == 0.0


def test_the_encoder_sees_the_users_intention_and_believed_position():
    seen = []

    class Recording:
        def step(self, features):
            seen.append(features)
            return np.zeros(3, dtype=int)
    loop = ClosedLoop(user(5), Recording(), GridTask(sequence(3, 5)), START)
    log = loop.run(50)
    seen = np.array(seen)
    np.testing.assert_allclose(seen[:, :2], log["intended"])
    np.testing.assert_allclose(seen[:, 2], np.hypot(*log["intended"].T))
    np.testing.assert_allclose(seen[:, 3:], log["cursor"], atol=1e-12)


def test_the_cursor_stops_at_the_edge_of_the_screen():
    class Runaway:
        def step(self, counts):
            return np.array([1.0, -1.0])
    task = GridTask(sequence(5, 7))
    loop = ClosedLoop(user(7), tuned_encoder().live(np.random.default_rng(7)), task, START, decoder=Runaway())
    log = loop.run(500)
    low, high = task.bounds
    np.testing.assert_allclose(low, [-0.06, 0.0])
    np.testing.assert_allclose(high, [0.06, 0.12])
    np.testing.assert_allclose(log["cursor"][-1], [0.06, 0.0])
    assert (log["cursor"] >= low - 1e-12).all() and (log["cursor"] <= high + 1e-12).all()


def test_a_position_that_is_not_a_number_is_on_no_square():
    task = GridTask(sequence(5, 7))
    assert task.locate([np.nan, 0.06]) is None and task.locate([0.0, np.inf]) is None
    assert task.locate(task.targets[9]) == 9
