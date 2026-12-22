import numpy as np
from scipy.special import gammaln
from sklearn.decomposition import FactorAnalysis

FEATURE_SETS = {
    "velocity": ("vx", "vy"),
    "velocity + speed": ("vx", "vy", "speed"),
    "velocity + speed + position": ("vx", "vy", "speed", "px", "py"),
}


def kinematic_features(velocity, position, names):
    columns = {"vx": velocity[:, 0], "vy": velocity[:, 1], "speed": np.hypot(velocity[:, 0], velocity[:, 1])}
    if position is not None:
        columns["px"], columns["py"] = position[:, 0], position[:, 1]
    return np.column_stack([columns[n] for n in names])


def poisson_regression(X, y, alpha=1.0, iterations=100):
    X1 = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(X1.shape[1])
    w[-1] = np.log(max(y.mean(), 1e-6))
    penalty = alpha * np.eye(X1.shape[1])
    penalty[-1, -1] = 0.0
    for _ in range(iterations):
        mu = np.exp(np.clip(X1 @ w, -30, 10))
        step = np.linalg.solve((X1 * mu[:, None]).T @ X1 + penalty, X1.T @ (y - mu) - penalty @ w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def poisson_loglik(counts, rates):
    rates = np.maximum(rates, 1e-12)
    return float(np.sum(counts * np.log(rates) - rates - gammaln(counts + 1)))


def bits_per_spike(counts, rates, null_rates):
    null = np.broadcast_to(null_rates, counts.shape)
    return (poisson_loglik(counts, rates) - poisson_loglik(counts, null)) / (counts.sum() * np.log(2))


def pooled(x, width):
    n = len(x) // width
    return x[: n * width].reshape(n, width, *x.shape[1:]).sum(axis=1)


class EncodingModel:
    def __init__(self, factors=0, alpha=1.0, pool=5, min_rate=0.02):
        self.factors, self.alpha, self.pool, self.min_rate = factors, alpha, pool, min_rate

    def fit(self, counts, features):
        X, Y = np.vstack(features), np.vstack(counts)
        self.mean, self.scale = X.mean(axis=0), X.std(axis=0)
        Z = (X - self.mean) / self.scale
        self.weights = np.column_stack([poisson_regression(Z, Y[:, i], self.alpha) for i in range(Y.shape[1])])
        self.ceiling = Y.max(axis=0).astype(np.int64)
        self.gains = np.zeros((Y.shape[1], self.factors))
        self.persistence = np.zeros(self.factors)
        if self.factors:
            self._fit_shared(counts, features)
        return self

    def _fit_shared(self, counts, features):
        residuals, expected, runs = [], [], []
        for c, f in zip(counts, features):
            rates = self.rates(f)
            residuals.append(pooled(c - rates, self.pool))
            expected.append(pooled(rates, self.pool))
            runs.append(len(residuals[-1]))
        expected = np.vstack(expected)
        reliable = np.vstack(counts).mean(axis=0) >= self.min_rate
        scaled = (np.vstack(residuals) / np.sqrt(np.maximum(expected, 1e-9)))[:, reliable]
        fa = FactorAnalysis(self.factors, random_state=0).fit(scaled)
        z = fa.transform(scaled)
        z /= z.std(axis=0)
        self.gains[reliable] = fa.components_.T / np.sqrt(expected[:, reliable].mean(axis=0))[:, None]
        bounds = np.cumsum([0] + runs)
        spans = [(s, e) for s, e in zip(bounds[:-1], bounds[1:]) if e - s > 2]
        lag1 = np.vstack([z[s : e - 2] * z[s + 1 : e - 1] for s, e in spans]).mean(axis=0)
        lag2 = np.vstack([z[s : e - 2] * z[s + 2 : e] for s, e in spans]).mean(axis=0)
        per_window = np.clip(lag2 / lag1, 1e-3, 0.999)
        self.persistence = per_window ** (1.0 / self.pool)

    def log_rates(self, features):
        Z = (features - self.mean) / self.scale
        return Z @ self.weights[:-1] + self.weights[-1]

    def rates(self, features):
        return np.exp(self.log_rates(features))

    def latent(self, n, rng):
        z = np.zeros((n, self.factors))
        if not self.factors:
            return z
        noise = rng.standard_normal((n, self.factors)) * np.sqrt(1 - self.persistence**2)
        z[0] = rng.standard_normal(self.factors)
        for t in range(1, n):
            z[t] = self.persistence * z[t - 1] + noise[t]
        return z

    def simulate(self, features, rng, shared=True):
        eta = self.log_rates(features)
        if shared and self.factors:
            g = self.gains
            eta = eta + self.latent(len(features), rng) @ g.T - 0.5 * (g**2).sum(axis=1)
        return np.minimum(rng.poisson(np.exp(eta)), self.ceiling)

    def live(self, rng, shared=True):
        return LiveEncoder(self, rng, shared)


class LiveEncoder:
    def __init__(self, model, rng, shared=True):
        self.model, self.rng = model, rng
        self.shared = shared and model.factors > 0
        self.z = rng.standard_normal(model.factors) if self.shared else None
        self.correction = 0.5 * (model.gains**2).sum(axis=1)

    def step(self, features):
        m = self.model
        eta = m.log_rates(np.asarray(features, dtype=float)[None, :])[0]
        if self.shared:
            eta = eta + m.gains @ self.z - self.correction
            self.z = m.persistence * self.z + np.sqrt(1 - m.persistence**2) * self.rng.standard_normal(m.factors)
        return np.minimum(self.rng.poisson(np.exp(eta)), m.ceiling)
