from collections import deque

import numpy as np

PRIOR_SPEED = 0.1
FLOOR_S = 0.25
RIDGE = 1e-4
MAX_LAG_S = 0.4
ARRIVED_M = 0.01
LAPSE_S = (0.5, 1.5)


class SimulatedUser:
    def __init__(self, stiffness=60.0, damping=15.0, reaction=0.25, reaction_sd=0.0, aim=0.0, aim_tau=0.2,
                 noise=0.0, tremor=0.0, max_speed=np.inf, delay=0.12, dt=0.02, rng=None, adapt=0.0, span=0.3,
                 effort=None, correction=None, share=1.0, lapse=0.0):
        self.stiffness, self.damping, self.dt = stiffness, damping, dt
        self.reaction, self.reaction_sd, self.correction = reaction, reaction_sd, correction
        self.share, self.lapse = share, lapse
        self.aim, self.aim_decay = aim, np.exp(-dt / aim_tau)
        self.noise, self.tremor, self.max_speed = noise, tremor, max_speed
        self.delay_steps = int(round(delay / dt))
        self.rng = rng if rng is not None else np.random.default_rng()
        self.adapt = adapt
        self.effort = max_speed if effort is None else effort
        self.fresh, self.impaired = None, (0.0, 0.0)
        if adapt:
            self.span, self.max_lag = int(round(span / dt)), int(round(MAX_LAG_S / dt))
            self.keep = np.exp(-dt / adapt)
            self.weight = np.diag([PRIOR_SPEED ** 2, PRIOR_SPEED ** 2, 1.0]) / dt
            self.prior = np.hstack([np.eye(2), np.zeros((2, 1))])
            self.start = np.full(2, float(adapt))
            lags = self.max_lag + 1
            self.zz = np.zeros((2, lags, 3, 3))
            self.vz = np.zeros((2, lags, 3))
            self.model, self.lag = self.prior.copy(), 0
        self.reset()

    def impair(self, tired, distracted):
        if self.fresh is None:
            self.fresh = (self.stiffness, self.damping, self.tremor, self.max_speed, self.effort, self.lapse)
        stiffness, damping, tremor, max_speed, effort, lapse = self.fresh
        left = 1 - tired
        self.stiffness, self.damping = stiffness * left ** 2, damping * left
        self.max_speed, self.effort = max_speed * left, effort * left
        self.tremor = tremor * (1 + tired)
        self.lapse = lapse + (1 - lapse) * distracted
        self.impaired = (tired, distracted)

    def reset(self):
        self.velocity = np.zeros(2)
        self.last_estimate = self.last_aim = None
        self.cursors = deque(maxlen=self.delay_steps + 1)
        self.shown = self.goal = self.pending = None
        self.offset = np.zeros(2)
        self.countdown = 0
        if not self.adapt:
            self.commands = deque(maxlen=self.delay_steps)
            return
        self.commands = deque(maxlen=self.delay_steps + self.max_lag)
        self.seen = deque(maxlen=self.span + 1)
        self.walls = deque(maxlen=self.span + 1)
        self.history = deque(maxlen=self.delay_steps + self.span + self.max_lag)

    @property
    def gain(self):
        if not self.adapt:
            return np.eye(2)
        if self.share == 1.0:
            return self.model[:, :2]
        return np.eye(2) + self.share * (self.model[:, :2] - np.eye(2))

    @property
    def bias(self):
        if not self.adapt:
            return np.zeros(2)
        return self.model[:, 2] if self.share == 1.0 else self.share * self.model[:, 2]

    def belief(self):
        if not self.adapt:
            return None
        return {"gain": self.gain.tolist(), "bias": self.bias.tolist(), "lag_s": self.lag * self.dt}

    def learn(self, bounds):
        if len(self.cursors) <= self.delay_steps:
            return
        seen = self.cursors[0]
        self.seen.append(seen)
        wall = np.zeros(2, dtype=bool) if bounds is None else (seen <= bounds[0]) | (seen >= bounds[1])
        self.walls.append(wall)
        if len(self.seen) <= self.span or len(self.history) < self.history.maxlen:
            return
        moved = (self.seen[-1] - self.seen[0]) / (self.span * self.dt)
        pushes = np.array(self.history)[::-1]
        sums = np.vstack([np.zeros(2), np.cumsum(pushes, axis=0)])
        first = self.delay_steps + np.arange(self.max_lag + 1)
        pushed = (sums[first + self.span] - sums[first]) / self.span
        usable = ~np.any(self.walls, axis=0) & np.isfinite(moved)
        if not np.all(np.isfinite(pushed)):
            usable[:] = False
        if not usable.any():
            return
        z = np.hstack([pushed, np.ones((len(pushed), 1))])
        outer = z[:, :, None] * z[:, None, :]
        for axis in np.flatnonzero(usable):
            self.zz[axis] = self.keep * self.zz[axis] + outer
            self.vz[axis] = self.keep * self.vz[axis] + moved[axis] * z
            self.start[axis] *= self.keep
        self.refit()

    def refit(self):
        floor = FLOOR_S * self.weight
        explained = np.zeros(self.max_lag + 1)
        for axis in range(2):
            fit = np.linalg.solve(self.zz[axis] + floor, self.vz[axis][..., None])[..., 0]
            explained += np.sum(fit * self.vz[axis], axis=1)
        self.lag = int(np.argmax(explained))
        for axis in range(2):
            prior = (self.start[axis] + FLOOR_S) * self.weight
            self.model[axis] = np.linalg.solve(self.zz[axis][self.lag] + prior,
                                               self.vz[axis][self.lag] + self.prior[axis] @ prior)

    def command(self, wanted):
        g = self.gain
        push = np.linalg.solve(g.T @ g + RIDGE * np.eye(2), g.T @ (wanted - self.bias))
        size = np.hypot(*push)
        if size > self.effort:
            push = push * (self.effort / size)
        return push

    def estimate(self):
        seen = self.cursors[0]
        if not self.adapt:
            return seen + self.dt * np.sum(self.commands, axis=0) if self.commands else seen.copy()
        recent = list(self.commands)[-(self.delay_steps + self.lag):] if self.delay_steps + self.lag else []
        return seen + self.dt * np.sum(recent, axis=0) if recent else seen.copy()

    def reaction_steps(self, mean=None):
        mean = self.reaction if mean is None else mean
        if self.reaction_sd <= 0:
            steps = int(round(mean / self.dt))
        else:
            shape = (self.reaction / self.reaction_sd) ** 2
            steps = int(round(self.rng.gamma(shape, mean / shape) / self.dt))
        if self.lapse > 0 and self.rng.random() < self.lapse:
            steps += int(round(self.rng.uniform(*LAPSE_S) / self.dt))
        return steps

    def watch(self, target, estimate):
        if self.shown is None or np.any(target != self.shown):
            self.shown = target
            if self.goal is None:
                self.goal = target
            else:
                midway = self.correction is not None and np.hypot(*(self.goal - estimate)) > ARRIVED_M
                self.pending, self.countdown = target, self.reaction_steps(self.correction if midway else None)
        if self.pending is not None:
            if self.countdown <= 0:
                distance = np.hypot(*(self.pending - estimate))
                self.goal, self.pending = self.pending, None
                self.offset = self.aim * distance * self.rng.standard_normal(2)
            self.countdown -= 1
        self.offset = self.offset * self.aim_decay
        return self.goal + self.offset

    def step(self, cursor, target, bounds=None):
        self.cursors.append(np.asarray(cursor, dtype=float))
        if self.adapt:
            self.learn(bounds)
        estimate = self.estimate()
        aim = self.last_aim = self.watch(np.array(target, dtype=float), estimate)
        seen_velocity = np.zeros(2) if self.last_estimate is None else (estimate - self.last_estimate) / self.dt
        self.last_estimate = estimate
        push = self.stiffness * (aim - estimate) - self.damping * seen_velocity
        push = push + (self.noise * np.abs(push) + self.tremor) * self.rng.standard_normal(2)
        self.velocity = self.velocity + self.dt * push
        speed = np.hypot(*self.velocity)
        if speed > self.max_speed:
            self.velocity = self.velocity * (self.max_speed / speed)
        if not self.adapt:
            if self.delay_steps:
                self.commands.append(self.velocity.copy())
            return self.velocity.copy()
        sent = self.command(self.velocity)
        self.commands.append(self.gain @ sent + self.bias)
        self.history.append(sent.copy())
        return sent.copy()
