import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.covariance import ledoit_wolf


def covariances(windows):
    return np.stack([ledoit_wolf(window.T)[0] for window in windows])


def _apply(matrices, function):
    values, vectors = np.linalg.eigh(matrices)
    return (vectors * function(values)[..., None, :]) @ np.swapaxes(vectors, -1, -2)


def sqrtm(matrices):
    return _apply(matrices, np.sqrt)


def invsqrtm(matrices):
    return _apply(matrices, lambda v: 1.0 / np.sqrt(v))


def logm(matrices):
    return _apply(matrices, np.log)


def expm(matrices):
    return _apply(matrices, np.exp)


def powm(matrices, power):
    return _apply(matrices, lambda v: v ** power)


def _symmetric(matrices):
    return (matrices + np.swapaxes(matrices, -1, -2)) / 2


def whiten(matrices, reference):
    inverse = invsqrtm(reference)
    return _symmetric(inverse @ matrices @ inverse)


def distance(a, b):
    return float(np.sqrt(np.sum(np.log(np.linalg.eigvalsh(whiten(b, a))) ** 2)))


def mean(matrices, tol=1e-8, max_iter=50):
    current = expm(np.mean(logm(matrices), axis=0))
    for _ in range(max_iter):
        root, inverse = sqrtm(current), invsqrtm(current)
        step = np.mean(logm(_symmetric(inverse @ matrices @ inverse)), axis=0)
        current = _symmetric(root @ expm(step) @ root)
        if np.linalg.norm(step) < tol:
            break
    return current


def geodesic(a, b, t):
    root, inverse = sqrtm(a), invsqrtm(a)
    return _symmetric(root @ powm(_symmetric(inverse @ b @ inverse), t) @ root)


def tangent_vectors(matrices, reference):
    logs = logm(whiten(matrices, reference))
    rows, cols = np.triu_indices(logs.shape[-1])
    weights = np.where(rows == cols, 1.0, np.sqrt(2.0))
    return logs[..., rows, cols] * weights


class RunningMean:
    def __init__(self, size, prior=None, memory=None):
        self.prior = np.eye(size) if prior is None else prior
        self.memory = memory
        self.reset()

    def reset(self):
        self.value, self.count = self.prior.copy(), 0

    def update(self, matrix):
        self.count += 1
        weight = 1.0 / self.count
        if self.memory is not None:
            weight = max(weight, 1.0 / self.memory)
        self.value = geodesic(self.value, matrix, weight)


class TangentSpace(BaseEstimator, TransformerMixin):
    def __init__(self, reference="mean"):
        self.reference = reference

    def fit(self, X, y=None):
        self.reference_ = mean(X) if self.reference == "mean" else np.eye(X.shape[-1])
        return self

    def transform(self, X):
        return tangent_vectors(X, self.reference_)
