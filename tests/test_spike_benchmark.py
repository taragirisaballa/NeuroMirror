import numpy as np

from neuromirror.kinematics import r2
from neuromirror.spike_benchmark import r2_from, resamples, score, stream_rows, trial_stats
from neuromirror.spikes import LiveBinner, bin_counts


class FakeTask:
    def __init__(self, n_trials=30, seed=0):
        rng = np.random.default_rng(seed)
        self.targets = rng.normal(size=(n_trials * 20, 2))
        self.test = [(i, 20 * i, 20 * i + 20) for i in range(n_trials)]
        self.test_groups = np.arange(n_trials) % 3 == 0


def test_r2_from_trial_sums_equals_r2_on_the_concatenated_trials():
    task = FakeTask()
    guess = task.targets + np.random.default_rng(1).normal(scale=0.7, size=task.targets.shape)
    stats = trial_stats(task, guess)
    chosen = [0, 3, 4, 4, 9]
    weights = np.bincount(chosen, minlength=len(task.test)).astype(float)
    truth = np.vstack([task.targets[a:b] for k in chosen for _, a, b in [task.test[k]]])
    pred = np.vstack([guess[a:b] for k in chosen for _, a, b in [task.test[k]]])
    np.testing.assert_allclose(r2_from(stats, weights), r2(truth, pred), rtol=1e-12)


def test_score_is_the_mean_over_the_two_groups():
    task = FakeTask()
    guess = task.targets * 0.5
    stats = trial_stats(task, guess)
    ones = np.ones(len(task.test))
    expected = np.mean([r2(np.vstack([task.targets[a:b] for i, a, b in task.test if task.test_groups[i] == flag]),
                           np.vstack([guess[a:b] for i, a, b in task.test if task.test_groups[i] == flag]))
                        for flag in (False, True)])
    np.testing.assert_allclose(score(task, stats, ones), expected, rtol=1e-12)


def test_resamples_keep_each_groups_size():
    task = FakeTask()
    weights = resamples(task, n=50)
    np.testing.assert_array_equal(weights[:, task.test_groups].sum(axis=1), task.test_groups.sum())
    np.testing.assert_array_equal(weights[:, ~task.test_groups].sum(axis=1), (~task.test_groups).sum())
    assert len({w.tobytes() for w in weights}) == 50


def test_any_packet_size_gives_the_same_bins():
    rng = np.random.default_rng(0)
    ticks = np.sort(rng.integers(0, 5000, 2000))
    units = rng.integers(0, 4, 2000)
    offline = bin_counts(ticks, units, 4, 20, 0, 5000)
    for period in (1, 7, 10, 50, 333):
        binner = LiveBinner(4, 20, 0, period)
        np.testing.assert_array_equal(binner.push(stream_rows(ticks, units, 0, 5000, period)), offline)
        assert binner.gaps == [] and all(binner.complete)
