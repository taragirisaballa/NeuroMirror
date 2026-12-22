from collections import deque

import numpy as np


class SimulatedUser:
    def __init__(self, stiffness=60.0, damping=15.0, reaction=0.25, reaction_sd=0.0, aim=0.0, aim_tau=0.2,
                 noise=0.0, tremor=0.0, max_speed=np.inf, delay=0.12, dt=0.02, rng=None):
        self.stiffness, self.damping, self.dt = stiffness, damping, dt
        self.reaction, self.reaction_sd = reaction, reaction_sd
        self.aim, self.aim_decay = aim, np.exp(-dt / aim_tau)
        self.noise, self.tremor, self.max_speed = noise, tremor, max_speed
        self.delay_steps = int(round(delay / dt))
        self.rng = rng if rng is not None else np.random.default_rng()
        self.reset()

    def reset(self):
        self.velocity = np.zeros(2)
        self.last_estimate = self.last_aim = None
        self.cursors = deque(maxlen=self.delay_steps + 1)
        self.commands = deque(maxlen=self.delay_steps)
        self.shown = self.goal = self.pending = None
        self.offset = np.zeros(2)
        self.countdown = 0

    def estimate(self):
        seen = self.cursors[0]
        return seen + self.dt * np.sum(self.commands, axis=0) if self.commands else seen.copy()

    def reaction_steps(self):
        if self.reaction_sd <= 0:
            return int(round(self.reaction / self.dt))
        shape = (self.reaction / self.reaction_sd) ** 2
        return int(round(self.rng.gamma(shape, self.reaction / shape) / self.dt))

    def watch(self, target, estimate):
        if self.shown is None or np.any(target != self.shown):
            self.shown = target
            if self.goal is None:
                self.goal = target
            else:
                self.pending, self.countdown = target, self.reaction_steps()
        if self.pending is not None:
            if self.countdown <= 0:
                distance = np.hypot(*(self.pending - estimate))
                self.goal, self.pending = self.pending, None
                self.offset = self.aim * distance * self.rng.standard_normal(2)
            self.countdown -= 1
        self.offset = self.offset * self.aim_decay
        return self.goal + self.offset

    def step(self, cursor, target):
        self.cursors.append(np.asarray(cursor, dtype=float))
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
        if self.delay_steps:
            self.commands.append(self.velocity.copy())
        return self.velocity.copy()
