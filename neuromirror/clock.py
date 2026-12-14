import time

import numpy as np


class Schedule:
    def __init__(self, sampling_rate, speed=1.0):
        if sampling_rate <= 0:
            raise ValueError("sampling rate must be positive")
        if speed <= 0:
            raise ValueError("speed must be positive")
        self.rate = sampling_rate * speed
        self.start_time = None
        self.paused_at = None
        self.paused_total = 0.0

    def start(self, now):
        self.start_time = now
        self.paused_at = None
        self.paused_total = 0.0

    def due(self, index):
        if self.start_time is None:
            raise RuntimeError("schedule has not started")
        return self.start_time + self.paused_total + np.asarray(index) / self.rate

    def pause(self, now):
        if self.paused_at is None:
            self.paused_at = now

    def resume(self, now):
        if self.paused_at is not None:
            self.paused_total += now - self.paused_at
            self.paused_at = None


def chunks(n_samples, chunk_size):
    if chunk_size < 1:
        raise ValueError("chunk size must be at least 1")
    for start in range(0, n_samples, chunk_size):
        yield start, min(start + chunk_size, n_samples)


def wait_until(deadline, clock, sleep=time.sleep, margin=0.001, step=0.001):
    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            return
        if remaining > margin:
            sleep(min(remaining - margin, step))
