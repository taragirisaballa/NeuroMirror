import numpy as np


def lagged(counts, history):
    n, units = counts.shape
    padded = np.vstack([np.zeros((history - 1, units)), counts])
    rows = np.stack([padded[i : i + n] for i in range(history - 1, -1, -1)], axis=1)
    return np.hstack([rows.reshape(n, history * units), np.ones((n, 1))])


def r2(truth, predicted):
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    residual = ((truth - predicted) ** 2).sum(axis=0)
    total = ((truth - truth.mean(axis=0)) ** 2).sum(axis=0)
    return float(np.mean(1 - residual / total))


class WienerFilter:
    name = "Wiener filter"

    def __init__(self, history=10, alpha=1.0):
        self.history, self.alpha = history, alpha

    def fit(self, counts, targets):
        X = np.vstack([lagged(c, self.history) for c in counts])
        y = np.vstack(targets)
        penalty = self.alpha * np.eye(X.shape[1])
        penalty[-1, -1] = 0.0
        self.gram, self.cross = X.T @ X + penalty, X.T @ y
        self.weights = np.linalg.solve(self.gram, self.cross)
        self._reduced = {}
        return self

    def weights_for(self, columns):
        key = columns.tobytes()
        if key not in self._reduced:
            if len(self._reduced) >= 256:
                self._reduced.pop(next(iter(self._reduced)))
            self._reduced[key] = np.linalg.solve(self.gram[np.ix_(columns, columns)], self.cross[columns])
        return self._reduced[key]

    def predict(self, counts):
        return np.array([(row[None, :] @ self.weights)[0] for row in lagged(counts, self.history)])

    def live(self):
        return LiveWiener(self)


class LiveWiener:
    def __init__(self, model):
        self.model = model
        self.recent = None
        self.known = np.ones(model.history, dtype=bool)

    def step(self, row, alive=None, known=True):
        if self.recent is None:
            self.recent = np.zeros((self.model.history, len(row)))
        self.recent = np.vstack([self.recent[1:], row])
        self.known = np.append(self.known[1:], known)
        features = np.append(self.recent[::-1].ravel(), 1.0)
        if (alive is None or alive.all()) and self.known.all():
            return (features[None, :] @ self.model.weights)[0]
        usable = np.ones(len(row), dtype=bool) if alive is None else alive
        columns = np.append((self.known[::-1, None] & usable[None, :]).ravel(), True)
        return (features[columns][None, :] @ self.model.weights_for(columns))[0]

    def skip(self, row):
        return self.step(np.zeros_like(row), known=False)


class KalmanFilter:
    name = "Kalman filter"

    def __init__(self, ridge=1e-3):
        self.ridge = ridge

    def fit(self, counts, targets):
        states = [np.hstack([t, np.ones((len(t), 1))]) for t in targets]
        before = np.vstack([s[:-1] for s in states])
        after = np.vstack([s[1:] for s in states])
        X, Z = np.vstack(states), np.vstack(counts)
        d = X.shape[1]
        self.A = np.linalg.solve(before.T @ before + self.ridge * np.eye(d), before.T @ after).T
        self.A[-1] = 0.0
        self.A[-1, -1] = 1.0
        self.W = np.cov((after - before @ self.A.T).T)
        self.W[-1] = 0.0
        self.W[:, -1] = 0.0
        self.H = np.linalg.solve(X.T @ X + self.ridge * np.eye(d), X.T @ Z).T
        self.Q = np.cov((Z - X @ self.H.T).T) + self.ridge * np.eye(Z.shape[1])
        self.start = X.mean(axis=0)
        self.start_cov = np.cov(X.T)
        return self

    def predict(self, counts):
        live = self.live()
        return np.array([live.step(row) for row in counts])

    def live(self):
        return LiveKalman(self)


class LiveKalman:
    def __init__(self, model):
        self.model = model
        self.x = model.start.copy()
        self.P = model.start_cov.copy()

    def step(self, z, alive=None):
        m = self.model
        H, Q = m.H, m.Q
        if alive is not None and not alive.all():
            H, Q, z = H[alive], Q[np.ix_(alive, alive)], z[alive]
        x = m.A @ self.x
        P = m.A @ self.P @ m.A.T + m.W
        if len(z) == 0:
            self.x, self.P = x, P
            return self.x[:-1].copy()
        S = H @ P @ H.T + Q
        K = np.linalg.solve(S, H @ P).T
        self.x = x + K @ (z - H @ x)
        self.P = P - K @ H @ P
        return self.x[:-1].copy()

    def skip(self, z):
        return self.step(z, alive=np.zeros(len(z), dtype=bool))


class RunningNormalizer:
    def __init__(self, mean, var, halflife=3000):
        self.mean, self.var = np.asarray(mean, dtype=float), np.asarray(var, dtype=float)
        self.decay = 0.5 ** (1.0 / halflife)

    def live(self):
        return LiveNormalizer(self)

    def run(self, counts):
        live = self.live()
        return np.array([live.step(row) for row in counts])


class LiveNormalizer:
    def __init__(self, normalizer):
        self.decay = normalizer.decay
        self.mean, self.var = normalizer.mean.copy(), normalizer.var.copy()

    def step(self, row, alive=None):
        out = (row - self.mean) / np.sqrt(self.var + 1e-4)
        update = np.ones(len(row), dtype=bool) if alive is None else alive
        delta = row - self.mean
        self.mean = np.where(update, self.mean + (1 - self.decay) * delta, self.mean)
        self.var = np.where(update, self.decay * (self.var + (1 - self.decay) * delta**2), self.var)
        return out


class SilenceGuard:
    def __init__(self, rates, threshold=1e-6):
        self.limit = np.ceil(-np.log(threshold) / np.maximum(np.asarray(rates, dtype=float), 1e-12))

    def live(self):
        return LiveSilenceGuard(self.limit)


class LiveSilenceGuard:
    def __init__(self, limit):
        self.limit = limit
        self.silent = np.zeros(len(limit))

    def step(self, row):
        self.silent = np.where(row > 0, 0, self.silent + 1)
        return self.silent < self.limit


class Chain:
    def __init__(self, model, normalizer=None, guard=None, gaps=False):
        self.model, self.normalizer, self.guard, self.gaps = model, normalizer, guard, gaps
        parts = ([model.name] + (["normalized"] if normalizer else []) + (["silence guard"] if guard else [])
                 + (["gap aware"] if gaps else []))
        self.name = ", ".join(parts)

    def live(self):
        return LiveChain(self)

    def predict(self, counts, complete=None):
        live = self.live()
        if complete is None:
            return np.array([live.step(row) for row in counts])
        return np.array([live.step(row) if ok else live.missing(row) for row, ok in zip(counts, complete)])


class LiveChain:
    def __init__(self, chain):
        self.normalizer = chain.normalizer.live() if chain.normalizer else None
        self.guard = chain.guard.live() if chain.guard else None
        self.model = chain.model.live()
        self.gaps = chain.gaps

    def step(self, row):
        alive = self.guard.step(row) if self.guard else None
        if self.normalizer:
            row = self.normalizer.step(row, alive)
        return self.model.step(row, alive)

    def missing(self, row):
        return self.model.skip(row) if self.gaps else self.step(row)
