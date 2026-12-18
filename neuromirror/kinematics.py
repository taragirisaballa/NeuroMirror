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
        self.weights = np.linalg.solve(X.T @ X + penalty, X.T @ y)
        return self

    def predict(self, counts):
        return np.array([(row[None, :] @ self.weights)[0] for row in lagged(counts, self.history)])

    def live(self):
        return LiveWiener(self)


class LiveWiener:
    def __init__(self, model):
        self.model = model
        self.recent = None

    def step(self, row):
        if self.recent is None:
            self.recent = np.zeros((self.model.history, len(row)))
        self.recent = np.vstack([self.recent[1:], row])
        features = np.append(self.recent[::-1].ravel(), 1.0)
        return (features[None, :] @ self.model.weights)[0]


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

    def step(self, z):
        m = self.model
        x = m.A @ self.x
        P = m.A @ self.P @ m.A.T + m.W
        S = m.H @ P @ m.H.T + m.Q
        K = np.linalg.solve(S, m.H @ P).T
        self.x = x + K @ (z - m.H @ x)
        self.P = P - K @ m.H @ P
        return self.x[:-1].copy()
