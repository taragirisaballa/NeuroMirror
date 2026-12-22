import numpy as np

from neuromirror.encoding import (EncodingModel, bits_per_spike, kinematic_features, poisson_loglik,
                                  poisson_regression, pooled)


def smooth_velocity(n, rng, persistence=0.95):
    v = np.zeros((n, 2))
    for t in range(1, n):
        v[t] = persistence * v[t - 1] + rng.standard_normal(2) * 0.3
    return v


def test_poisson_regression_recovers_known_weights():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50000, 3))
    true = np.array([0.6, -0.4, 0.2, -1.5])
    y = rng.poisson(np.exp(X @ true[:3] + true[3]))
    np.testing.assert_allclose(poisson_regression(X, y, alpha=0.0), true, atol=0.03)


def test_features_follow_the_requested_names():
    v = np.array([[3.0, 4.0]])
    p = np.array([[1.0, 2.0]])
    np.testing.assert_allclose(kinematic_features(v, p, ("speed", "vx", "py")), [[5.0, 3.0, 2.0]])


def test_bits_per_spike_is_zero_for_the_null_and_positive_for_the_truth():
    rng = np.random.default_rng(1)
    rates = np.exp(rng.standard_normal((20000, 4)) * 0.8 - 2)
    counts = rng.poisson(rates)
    null = counts.mean(axis=0)
    assert abs(bits_per_spike(counts, np.broadcast_to(null, counts.shape), null)) < 1e-9
    assert bits_per_spike(counts, rates, null) > 0.1
    assert poisson_loglik(counts, rates) > poisson_loglik(counts, np.broadcast_to(null, counts.shape))


def test_pooled_sums_whole_windows_and_drops_the_rest():
    x = np.arange(12).reshape(6, 2)
    np.testing.assert_array_equal(pooled(x, 4), [[12, 16]])


def synthetic(rng, n=60000, units=30):
    v = smooth_velocity(n, rng)
    tuning = np.column_stack([rng.standard_normal((units, 2)) * 0.5, np.log(rng.uniform(0.05, 0.3, units))])
    truth = EncodingModel(factors=1)
    truth.mean, truth.scale = v.mean(axis=0), v.std(axis=0)
    truth.weights = np.vstack([tuning[:, :2].T, tuning[:, 2]])
    truth.gains = rng.uniform(0.3, 0.6, (units, 1))
    truth.persistence = np.array([0.98])
    truth.ceiling = np.full(units, np.iinfo(np.int64).max)
    return v, truth


def test_fit_recovers_tuning_and_shared_noise():
    rng = np.random.default_rng(2)
    v, truth = synthetic(rng)
    counts = truth.simulate(v, rng)
    runs = [slice(i, i + 3000) for i in range(0, len(v), 3000)]
    fitted = EncodingModel(factors=1, alpha=0.0).fit([counts[r] for r in runs], [v[r] for r in runs])
    np.testing.assert_allclose(fitted.weights[:2] * truth.scale[:, None] / fitted.scale[:, None],
                               truth.weights[:2], atol=0.08)
    implied = fitted.gains @ fitted.gains.T
    true_cov = truth.gains @ truth.gains.T
    off = ~np.eye(len(implied), dtype=bool)
    assert np.corrcoef(implied[off], true_cov[off])[0, 1] > 0.8
    assert 0.6 < implied[off].mean() / true_cov[off].mean() < 1.4
    assert 0.97 < fitted.persistence[0] < 0.99


def test_units_too_quiet_to_estimate_get_no_shared_gain():
    rng = np.random.default_rng(6)
    v, truth = synthetic(rng)
    truth.weights[-1, 0] = np.log(0.005)
    counts = truth.simulate(v, rng)
    runs = [slice(i, i + 3000) for i in range(0, len(v), 3000)]
    fitted = EncodingModel(factors=1).fit([counts[r] for r in runs], [v[r] for r in runs])
    assert counts[:, 0].mean() < 0.02
    np.testing.assert_array_equal(fitted.gains[0], 0.0)
    assert (np.abs(fitted.gains[1:]) > 0).all()


def test_shared_noise_keeps_mean_rates():
    rng = np.random.default_rng(3)
    v, truth = synthetic(rng, n=200000)
    with_noise = truth.simulate(v, np.random.default_rng(4)).mean(axis=0)
    without = truth.simulate(v, np.random.default_rng(4), shared=False).mean(axis=0)
    np.testing.assert_allclose(with_noise, without, rtol=0.1)


def test_simulation_is_reproducible_from_the_seed():
    rng = np.random.default_rng(5)
    v, truth = synthetic(rng, n=2000)
    a = truth.simulate(v, np.random.default_rng(9))
    b = truth.simulate(v, np.random.default_rng(9))
    np.testing.assert_array_equal(a, b)


def test_simulated_counts_never_pass_the_most_seen_in_training():
    rng = np.random.default_rng(7)
    v, truth = synthetic(rng)
    counts = truth.simulate(v, rng)
    runs = [slice(i, i + 3000) for i in range(0, len(v), 3000)]
    fitted = EncodingModel(factors=1).fit([counts[r] for r in runs], [v[r] for r in runs])
    fitted.gains *= 3
    simulated = fitted.simulate(v, np.random.default_rng(8))
    assert (simulated <= counts.max(axis=0)).all()
    assert (simulated == counts.max(axis=0)).any()


def test_live_encoder_matches_the_batch_simulation():
    rng = np.random.default_rng(10)
    v, truth = synthetic(rng, n=40000)
    batch = truth.simulate(v, np.random.default_rng(11))
    live = truth.live(np.random.default_rng(12))
    stepped = np.array([live.step(row) for row in v])
    np.testing.assert_allclose(stepped.mean(axis=0), batch.mean(axis=0), rtol=0.15)
    pool = lambda c: pooled(c, 5)
    shared_corr = lambda c: np.corrcoef(pool(c).T)[np.triu_indices(c.shape[1], 1)].mean()
    assert abs(shared_corr(stepped) - shared_corr(batch)) < 0.02
    assert shared_corr(stepped) > 0.05


def test_live_encoder_without_shared_noise_uses_the_tuning_alone():
    rng = np.random.default_rng(13)
    v, truth = synthetic(rng, n=20000)
    live = truth.live(np.random.default_rng(14), shared=False)
    stepped = np.array([live.step(row) for row in v])
    np.testing.assert_allclose(stepped.mean(axis=0), truth.rates(v).mean(axis=0), rtol=0.1)
    assert abs(np.corrcoef(pooled(stepped - truth.rates(v), 5).T)[np.triu_indices(30, 1)].mean()) < 0.01


def test_simulated_counts_are_whole_numbers_even_when_fit_on_float_counts():
    rng = np.random.default_rng(15)
    v, truth = synthetic(rng, n=6000)
    counts = truth.simulate(v, rng).astype(float)
    fitted = EncodingModel().fit([counts], [v])
    assert fitted.simulate(v, rng).dtype.kind == "i"
    assert fitted.live(rng).step(v[0]).dtype.kind == "i"
