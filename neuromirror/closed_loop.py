import numpy as np

from neuromirror.encoding import kinematic_features

NAMES = ("vx", "vy", "speed", "px", "py")


class ClosedLoop:
    def __init__(self, user, encoder, task, start, decoder=None):
        self.user, self.encoder, self.task, self.decoder = user, encoder, task, decoder
        self.cursor = np.asarray(start, dtype=float)
        self.log = {"cursor": [], "intended": [], "decoded": [], "target": [], "counts": []}

    def step(self):
        task, user = self.task, self.user
        target = task.target.copy()
        intended = user.step(self.cursor, target)
        believed = user.last_estimate
        features = kinematic_features(intended[None, :], believed[None, :], NAMES)[0]
        counts = self.encoder.step(features)
        decoded = intended if self.decoder is None else self.decoder.step(counts)
        self.log["cursor"].append(self.cursor.copy())
        self.log["intended"].append(intended)
        self.log["decoded"].append(np.asarray(decoded, dtype=float))
        self.log["target"].append(target)
        self.log["counts"].append(counts)
        self.cursor = self.cursor + user.dt * np.asarray(decoded, dtype=float)
        task.step(self.cursor)

    def run(self, max_steps):
        for _ in range(max_steps):
            if self.task.done:
                break
            self.step()
        return {k: np.array(v) for k, v in self.log.items()}
