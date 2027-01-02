import numpy as np
import pytest

from neuromirror import mc_rtt
from neuromirror.encoding import (EncodingModel, bits_per_spike, dead_time_from_intervals, kinematic_features,
                                  poisson_loglik, poisson_regression, pooled)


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


def flat_model(rate, units, dead_bins):
    model = EncodingModel(dead_bins=dead_bins)
    model.mean, model.scale = np.zeros(2), np.ones(2)
    model.weights = np.vstack([np.zeros((2, units)), np.full(units, np.log(rate))])
    model.gains, model.persistence = np.zeros((units, 0)), np.zeros(0)
    model.ceiling = np.full(units, np.iinfo(np.int64).max)
    return model


def test_a_dead_time_keeps_the_mean_rate_and_makes_counts_as_regular_as_theory_says():
    rate, dead = 0.4, 0.38
    counts = flat_model(rate, 20, dead).simulate(np.zeros((20000, 2)), np.random.default_rng(20))
    assert counts.mean() == pytest.approx(rate, rel=0.02)
    windows = pooled(counts, 50)
    assert (windows.var(axis=0) / windows.mean(axis=0)).mean() == pytest.approx((1 - rate * dead) ** 2, rel=0.05)
    assert counts.max() == 3
    poisson = flat_model(rate, 20, 0.0).simulate(np.zeros((20000, 2)), np.random.default_rng(21))
    assert (counts >= 2).mean() < 0.6 * (poisson >= 2).mean()


def test_a_long_dead_time_caps_spikes_per_bin():
    counts = flat_model(1.0, 10, 0.6).simulate(np.zeros((5000, 2)), np.random.default_rng(22))
    assert counts.max() == 2 and counts.mean() == pytest.approx(1.0, rel=0.03)


def test_the_live_encoder_with_a_dead_time_is_the_batch_simulation_step_for_step():
    rng = np.random.default_rng(23)
    v, truth = synthetic(rng, n=3000)
    truth.dead_bins = 0.38
    batch = truth.simulate(v, np.random.default_rng(24), shared=False)
    live = truth.live(np.random.default_rng(24), shared=False)
    np.testing.assert_array_equal(np.array([live.step(row) for row in v]), batch)
    shared = truth.live(np.random.default_rng(25))
    assert np.array([shared.step(row) for row in v]).max() <= 3


def test_the_dead_time_estimate_recovers_a_hard_edge_and_a_ramp():
    rng = np.random.default_rng(26)
    edge = 0.0075 + rng.uniform(0, 0.05, 400000)
    assert dead_time_from_intervals(edge) == pytest.approx(0.0075, abs=1e-4)
    t = rng.uniform(0, 0.05, 800000)
    ramp = t[rng.uniform(size=len(t)) < np.clip((t - 0.006) / 0.003, 0, 1)]
    assert dead_time_from_intervals(ramp, plateau=(0.010, 0.014)) == pytest.approx(0.0075, abs=1.5e-4)


def test_intervals_keep_only_gaps_with_both_spikes_in_kept_bins():
    from neuromirror.mc_rtt import intervals
    ticks = np.array([31, 3, 5, 38, 12, 0, 25, 45])
    units = np.array([0, 1, 0, 1, 0, 0, 0, 1])
    keep = np.array([True, False, True, True])
    assert intervals(ticks, units, 2, 10, keep, 0.5).tolist() == [2.5, 3.0, 17.5]


def test_the_simulator_encoder_has_the_measured_dead_time():
    if not mc_rtt.PATH.exists():
        pytest.skip("needs the MC_RTT recording")
    encoder = mc_rtt.fit_encoder()
    assert encoder.dead_bins * mc_rtt.WIDTH_MS == pytest.approx(7.642, abs=0.001)
    assert encoder.compress == mc_rtt.SPEED_SCALE == 0.001 and mc_rtt.LAG_BINS == 6 and encoder.names == ("vx", "vy", "speed", "px", "py")


NAMES = ("vx", "vy", "speed", "px", "py")


def test_compressing_speed_keeps_direction_and_puts_speed_on_a_log_curve():
    model = EncodingModel(compress=0.002, names=NAMES)
    v = np.array([[0.3, -0.4, 0.5, 0.01, 0.02], [0.0, 0.0, 0.0, 0.03, 0.04], [np.nan, 0.1, np.nan, 0.0, 0.0]])
    out = model.transform(v)
    squashed = 0.002 * np.log1p(0.5 / 0.002)
    np.testing.assert_allclose(out[0], [0.6 * squashed, -0.8 * squashed, squashed, 0.01, 0.02])
    np.testing.assert_array_equal(out[1], v[1])
    assert np.isnan(out[2, 0]) and out[2, 3] == 0.0
    np.testing.assert_array_equal(v[0], [0.3, -0.4, 0.5, 0.01, 0.02])
    assert EncodingModel(names=NAMES).transform(v) is v
    with pytest.raises(ValueError, match="feature names"):
        EncodingModel(compress=0.002)


def saturating(rng, n=30000, units=25):
    theta = rng.uniform(0, 2 * np.pi, n)
    speed = rng.exponential(0.1, n) * (rng.random(n) < 0.7)
    v = np.column_stack([speed * np.cos(theta), speed * np.sin(theta), speed, rng.uniform(-0.06, 0.06, n),
                         rng.uniform(0, 0.12, n)])
    truth = EncodingModel(compress=0.002, names=NAMES)
    truth.mean, truth.scale = np.zeros(5), np.full(5, 0.004)
    truth.weights = np.vstack([rng.normal(0, 0.3, (2, units)), rng.normal(0.3, 0.1, units), np.zeros((2, units)),
                               np.full(units, np.log(0.4))])
    truth.gains, truth.persistence = np.zeros((units, 0)), np.zeros(0)
    truth.ceiling = np.full(units, np.iinfo(np.int64).max)
    return v, truth


def test_on_spikes_with_level_off_tuning_the_compressed_fit_wins_and_live_matches_batch():
    rng = np.random.default_rng(30)
    v, truth = saturating(rng)
    counts = truth.simulate(v, rng)
    train, test = slice(0, 20000), slice(20000, None)
    null = counts[train].mean(axis=0)
    score = {}
    for label, model in (("raw", EncodingModel()), ("compressed", EncodingModel(compress=0.002, names=NAMES))):
        model.fit([counts[train]], [v[train]])
        score[label] = bits_per_spike(counts[test], model.rates(v[test]), null)
    assert score["compressed"] > score["raw"] + 0.02
    model = EncodingModel(compress=0.002, names=NAMES).fit([counts[train]], [v[train]])
    live = model.live(np.random.default_rng(31), shared=False)
    batch = model.simulate(v[:300], np.random.default_rng(31), shared=False)
    np.testing.assert_array_equal(np.array([live.step(row) for row in v[:300]]), batch)


def wandering(rng, n):
    v = 0.02 * smooth_velocity(n, rng, 0.9)
    return np.column_stack([v, np.hypot(*v.T), rng.uniform(-0.06, 0.06, n), rng.uniform(0, 0.12, n)])


def test_a_memory_is_a_fading_average_of_the_movement_and_nothing_else():
    model = EncodingModel(names=NAMES, memory=(5, 20))
    x = wandering(np.random.default_rng(40), 400)
    out, state = model.inputs(x)
    assert out.shape == (400, 5 + 2 * 3)
    np.testing.assert_array_equal(out[:, :5], x)
    for k, tau in enumerate((5, 20)):
        keep = np.exp(-1 / tau)
        expected = x[0, :3]
        for t in range(400):
            expected = keep * expected + (1 - keep) * x[t, :3]
            np.testing.assert_allclose(out[t, 5 + 3 * k : 8 + 3 * k], expected, atol=1e-15)
    first, halfway = model.inputs(x[:150])
    np.testing.assert_array_equal(np.vstack([first, model.inputs(x[150:], halfway)[0]]), out)
    still = np.tile(x[7], (50, 1))
    np.testing.assert_allclose(model.inputs(still)[0][-1, 5:], np.tile(x[7, :3], 2))
    for bad in ({"memory": (5,)}, {"memory": (0,), "names": NAMES}, {"memory": (5,), "names": ("px", "py")}):
        with pytest.raises(ValueError, match="memory"):
            EncodingModel(**bad)


def test_neurons_with_a_memory_are_found_and_play_the_same_live_as_in_a_batch():
    rng = np.random.default_rng(41)
    v = wandering(rng, 30000)
    truth = EncodingModel(names=NAMES, memory=(10,))
    x = truth.inputs(v)[0]
    truth.mean, truth.scale = x.mean(axis=0), x.std(axis=0)
    truth.weights = np.vstack([np.zeros((5, 20)), rng.normal(0, 0.5, (2, 20)), np.zeros((1, 20)), np.full(20, np.log(0.3))])
    truth.gains, truth.persistence = np.zeros((20, 0)), np.zeros(0)
    truth.ceiling = np.full(20, 50)
    counts = truth.simulate(v, rng)
    train, test = slice(0, 20000), slice(20000, None)
    null = counts[train].mean(axis=0)
    score = {m: bits_per_spike(counts[test], EncodingModel(names=NAMES, memory=m).fit([counts[train]], [v[train]])
                               .rates(v[test]), null) for m in ((), (10,))}
    assert score[(10,)] > 1.3 * score[()]
    model = EncodingModel(factors=2, names=NAMES, memory=(3, 10), dead_bins=0.3).fit([counts[train]], [v[train]])
    live = model.live(np.random.default_rng(42), shared=False)
    batch = model.simulate(v[:300], np.random.default_rng(42), shared=False)
    np.testing.assert_array_equal(np.array([live.step(row) for row in v[:300]]), batch)


def test_turning_the_tuning_turns_the_memory_too():
    rng = np.random.default_rng(43)
    v = wandering(rng, 200)
    model = EncodingModel(names=NAMES, memory=(4, 15))
    x = model.inputs(v)[0]
    model.mean, model.scale, model.weights = x.mean(axis=0), x.std(axis=0), rng.normal(size=(12, 6))
    angle = 0.7
    c, s = np.cos(angle), np.sin(angle)
    spun = np.column_stack([c * v[:, 0] + s * v[:, 1], c * v[:, 1] - s * v[:, 0], v[:, 2:]])
    np.testing.assert_allclose(model.drive(x)[-1] + model.turned(x[-1], np.full(6, angle)), model.log_rates(spun)[-1])


def test_a_run_can_bring_the_movement_from_just_before_it():
    valid = np.ones(100, dtype=bool)
    valid[[0, 40]] = False
    led, lead = mc_rtt.with_lead([slice(1, 5), slice(20, 30), slice(41, 50), slice(60, 70)], valid, bins=15)
    assert led == [slice(1, 5), slice(5, 30), slice(41, 50), slice(45, 70)] and lead == [0, 15, 0, 15]
    rng = np.random.default_rng(44)
    v = wandering(rng, 3000)
    counts = rng.poisson(0.5, (3000, 4))
    cuts = [slice(k, k + 30) for k in range(0, 3000, 30)]
    whole = EncodingModel(factors=1, names=NAMES, memory=(4,)).fit([counts], [v])
    led, lead = mc_rtt.with_lead(cuts, np.ones(3000, dtype=bool), bins=3000)
    pieces = EncodingModel(factors=1, names=NAMES, memory=(4,)).fit([counts[r] for r in cuts], [v[r] for r in led], lead)
    np.testing.assert_allclose(pieces.weights, whole.weights, atol=1e-9)
    np.testing.assert_allclose(pieces.gains, whole.gains, atol=1e-9)
    with pytest.raises(ValueError, match="lead"):
        EncodingModel(names=NAMES, memory=(4,)).fit([counts[:30]], [v[:31]])
