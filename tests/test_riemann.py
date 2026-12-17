import numpy as np
import pytest

from neuromirror.riemann import (RunningMean, TangentSpace, covariances, distance, geodesic, mean,
                                 tangent_vectors, whiten)

estimation = pytest.importorskip("pyriemann.estimation")
geometry = pytest.importorskip("pyriemann.geometry")


def random_covariances(n=40, channels=6, seed=0):
    rng = np.random.default_rng(seed)
    mixing = rng.normal(size=(channels, channels))
    windows = np.einsum("ij,njt->nit", mixing, rng.normal(size=(n, channels, 200)))
    return windows, covariances(windows)


def test_covariances_match_reference():
    windows, ours = random_covariances()
    theirs = estimation.Covariances("lwf").fit_transform(windows)
    np.testing.assert_allclose(ours, theirs, rtol=1e-10)


def test_mean_distance_geodesic_and_tangent_space_match_reference():
    _, covs = random_covariances()
    ours = mean(covs)
    np.testing.assert_allclose(ours, geometry.mean.mean_riemann(covs), rtol=1e-6)
    assert distance(covs[0], covs[1]) == pytest.approx(
        geometry.distance.distance_riemann(covs[0], covs[1]), rel=1e-10)
    np.testing.assert_allclose(geodesic(covs[0], covs[1], 0.3),
                               geometry.geodesic.geodesic_riemann(covs[0], covs[1], 0.3),
                               rtol=1e-10)
    np.testing.assert_allclose(tangent_vectors(covs, ours),
                               geometry.tangentspace.tangent_space(covs, ours), atol=1e-10)


def test_mean_is_affine_invariant():
    _, covs = random_covariances()
    rng = np.random.default_rng(1)
    a = rng.normal(size=(6, 6))
    np.testing.assert_allclose(mean(a @ covs @ a.T), a @ mean(covs) @ a.T, rtol=1e-6)


def test_whitening_by_the_mean_centers_at_identity():
    _, covs = random_covariances()
    np.testing.assert_allclose(mean(whiten(covs, mean(covs))), np.eye(6), atol=1e-6)


def test_running_mean_approaches_batch_mean():
    _, covs = random_covariances(n=400)
    running = RunningMean(6)
    for c in covs:
        running.update(c)
    assert distance(running.value, mean(covs)) < 0.05 * distance(np.eye(6), mean(covs))


def test_running_mean_of_one_matrix_is_that_matrix():
    _, covs = random_covariances(n=1)
    running = RunningMean(6)
    running.update(covs[0])
    np.testing.assert_allclose(running.value, covs[0], rtol=1e-10)


def test_tangent_space_transformer_uses_training_mean():
    _, covs = random_covariances()
    model = TangentSpace().fit(covs[:20])
    np.testing.assert_allclose(model.transform(covs[20:]),
                               tangent_vectors(covs[20:], mean(covs[:20])))


def test_memory_caps_the_update_weight():
    _, covs = random_covariances(n=30)
    plain, forgetful = RunningMean(6), RunningMean(6, memory=10)
    for c in covs[:10]:
        plain.update(c), forgetful.update(c)
    np.testing.assert_allclose(forgetful.value, plain.value, rtol=1e-12)
    expected = plain.value
    for c in covs[10:]:
        forgetful.update(c)
        expected = geodesic(expected, c, 0.1)
    np.testing.assert_allclose(forgetful.value, expected, rtol=1e-10)


def test_memory_follows_a_change_that_the_plain_mean_misses():
    _, before = random_covariances(n=400, seed=0)
    _, after = random_covariances(n=200, seed=5)
    plain, forgetful = RunningMean(6), RunningMean(6, memory=40)
    for c in np.concatenate([before, after]):
        plain.update(c), forgetful.update(c)
    target = mean(after)
    assert distance(forgetful.value, target) < 0.5 * distance(plain.value, target)
