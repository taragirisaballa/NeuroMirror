import numpy as np
from scipy.special import gammaln
from sklearn.decomposition import FactorAnalysis

MAX_LOAD = 0.95
MOVING = ("vx", "vy", "speed")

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


def dead_time_from_intervals(intervals, plateau=(0.009, 0.012), width=0.00025):
    edges = np.arange(0.0, plateau[1] + width / 2, width)
    density, _ = np.histogram(intervals, edges)
    centers = edges[:-1] + width / 2
    level = density[(centers >= plateau[0]) & (centers < plateau[1])].mean()
    short = centers < plateau[0]
    return float(np.sum(1 - density[short] / level) * width)


class DeadTime:
    def __init__(self, dead, units, rng):
        self.dead = dead
        self.ready = np.zeros(units)
        self.left = rng.exponential(size=units)

    def step(self, rates, rng):
        rates = np.minimum(rates, MAX_LOAD / self.dead)
        hazard = rates / (1 - rates * self.dead)
        start = np.maximum(self.ready, 0.0)
        counts = np.zeros(len(rates), dtype=np.int64)
        trying = np.ones(len(rates), dtype=bool)
        while trying.any():
            with np.errstate(divide="ignore"):
                wait = np.where(hazard > 0, self.left / np.where(hazard > 0, hazard, 1.0), np.inf)
            fire = trying & (start + wait < 1.0)
            idle = trying & ~fire
            self.left[idle] = np.maximum(self.left[idle] - hazard[idle] * np.maximum(1.0 - start[idle], 0.0), 0.0)
            start[fire] += wait[fire] + self.dead
            counts[fire] += 1
            self.left[fire] = rng.exponential(size=int(fire.sum()))
            trying = fire
        self.ready = start - 1.0
        return counts


class EncodingModel:
    def __init__(self, factors=0, alpha=1.0, pool=5, min_rate=0.02, dead_bins=0.0, compress=0.0, names=None,
                 memory=()):
        if compress and (names is None or "vx" not in names or "vy" not in names):
            raise ValueError("compressing speed needs the feature names, including vx and vy")
        if memory and (names is None or not set(names) & set(MOVING) or min(memory) <= 0):
            raise ValueError("a memory needs the feature names, including vx, vy or speed, and time constants above 0")
        self.factors, self.alpha, self.pool, self.min_rate = factors, alpha, pool, min_rate
        self.dead_bins = dead_bins
        self.compress, self.names = compress, names
        self.memory = tuple(memory)

    def transform(self, features):
        if not self.compress:
            return features
        i, j = self.names.index("vx"), self.names.index("vy")
        speed = np.hypot(features[:, i], features[:, j])
        squashed = self.compress * np.log1p(speed / self.compress)
        factor = np.divide(squashed, speed, out=np.ones_like(speed), where=speed > 0)
        out = np.array(features, dtype=float)
        out[:, i] *= factor
        out[:, j] *= factor
        if "speed" in self.names:
            out[:, self.names.index("speed")] = squashed
        return out

    def remember(self, x, state=None):
        now = x[:, [i for i, name in enumerate(self.names) if name in MOVING]]
        keep = np.exp(-1 / np.asarray(self.memory, dtype=float))[:, None]
        state = np.tile(now[0], (len(keep), 1)) if state is None else state
        past = np.empty((len(x), *state.shape))
        for t, row in enumerate(now):
            state = keep * state + (1 - keep) * row
            past[t] = state
        return np.hstack([x, past.reshape(len(x), -1)]), state

    def inputs(self, features, state=None):
        x = self.transform(features)
        return self.remember(x, state) if self.memory else (x, None)

    def fit(self, counts, features, lead=None):
        lead = [0] * len(features) if lead is None else lead
        if [len(c) + n for c, n in zip(counts, lead)] != [len(f) for f in features]:
            raise ValueError("each run of features needs one row per row of counts, plus its lead")
        Y = np.vstack(counts)
        X = np.vstack([self.inputs(f)[0][n:] for f, n in zip(features, lead)])
        self.mean, self.scale = X.mean(axis=0), X.std(axis=0)
        Z = (X - self.mean) / self.scale
        self.weights = np.column_stack([poisson_regression(Z, Y[:, i], self.alpha) for i in range(Y.shape[1])])
        self.ceiling = Y.max(axis=0).astype(np.int64)
        self.gains = np.zeros((Y.shape[1], self.factors))
        self.persistence = np.zeros(self.factors)
        if self.factors:
            self._fit_shared(counts, features, lead)
        return self

    def _fit_shared(self, counts, features, lead):
        residuals, expected, runs = [], [], []
        for c, f, n in zip(counts, features, lead):
            rates = self.rates(f)[n:]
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
        return self.drive(self.inputs(features)[0])

    def drive(self, x):
        return (x - self.mean) / self.scale @ self.weights[:-1] + self.weights[-1]

    def turned(self, x, angles):
        if self.names is None or "vx" not in self.names or "vy" not in self.names:
            raise ValueError("turning the tuning needs the feature names, including vx and vy")
        moving = [name for name in self.names if name in MOVING]
        starts = [len(self.names) + k * len(moving) for k in range(len(self.memory))]
        pairs = [(self.names.index("vx"), self.names.index("vy"))]
        pairs += [(a + moving.index("vx"), a + moving.index("vy")) for a in starts]
        c, s = np.cos(angles), np.sin(angles)
        change = 0.0
        for i, j in pairs:
            dx, dy = c * x[i] + s * x[j] - x[i], c * x[j] - s * x[i] - x[j]
            change = change + dx / self.scale[i] * self.weights[i] + dy / self.scale[j] * self.weights[j]
        return change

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
        if not self.dead_bins:
            return np.minimum(rng.poisson(np.exp(eta)), self.ceiling)
        state = DeadTime(self.dead_bins, eta.shape[1], rng)
        counts = np.zeros(eta.shape, dtype=np.int64)
        for t, rates in enumerate(np.exp(eta)):
            counts[t] = state.step(rates, rng)
        return np.minimum(counts, self.ceiling)

    def live(self, rng, shared=True):
        return LiveEncoder(self, rng, shared)


class LiveEncoder:
    def __init__(self, model, rng, shared=True):
        self.model, self.rng = model, rng
        self.shared = shared and model.factors > 0
        self.z = rng.standard_normal(model.factors) if self.shared else None
        self.correction = 0.5 * (model.gains**2).sum(axis=1)
        self.dead = DeadTime(model.dead_bins, len(model.ceiling), rng) if model.dead_bins else None
        self.past = None

    def rates(self, features, turn=None):
        m = self.model
        features = np.asarray(features, dtype=float)[None, :]
        x, self.past = m.inputs(features, self.past)
        eta = m.drive(x)[0]
        if turn is not None:
            eta = eta + m.turned(x[0], turn)
        if self.shared:
            eta = eta + m.gains @ self.z - self.correction
            self.z = m.persistence * self.z + np.sqrt(1 - m.persistence**2) * self.rng.standard_normal(m.factors)
        return np.exp(eta)

    def step(self, features, turn=None):
        rates = self.rates(features, turn)
        if self.dead is None:
            return np.minimum(self.rng.poisson(rates), self.model.ceiling)
        return np.minimum(self.dead.step(rates, self.rng), self.model.ceiling)
