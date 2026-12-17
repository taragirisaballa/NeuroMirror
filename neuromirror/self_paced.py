import numpy as np

STATES = {"T0": 0, "T1": 1, "T2": 2}


def window_ends(n_samples, length, step):
    return np.arange(length, n_samples + 1, step)


def window_labels(ends, length, rate, events, settle=0.5, states=STATES):
    labels = np.full(len(ends), -1)
    for event in events:
        if event.label not in states:
            continue
        first = round((event.onset + settle) * rate)
        last = round((event.onset + event.duration) * rate)
        inside = (ends - length >= first) & (ends <= last)
        labels[inside] = states[event.label]
    return labels


class CusumTrigger:
    def __init__(self, threshold, refractory=0, floor=1e-6):
        self.threshold, self.refractory, self.floor = threshold, refractory, floor
        self.reset()

    def reset(self):
        self.evidence = np.zeros(2)
        self.cooldown = 0

    def step(self, proba):
        p = np.clip(proba, self.floor, 1.0)
        if self.cooldown > 0:
            self.cooldown -= 1
            return None
        self.evidence = np.maximum(0.0, self.evidence + np.log(p[1:] / p[0]))
        if self.evidence.max() <= self.threshold:
            return None
        command = int(np.argmax(self.evidence)) + 1
        self.evidence[:] = 0.0
        self.cooldown = self.refractory
        return command


class DwellTrigger:
    def __init__(self, threshold, dwell=4, refractory=0):
        self.threshold, self.dwell, self.refractory = threshold, dwell, refractory
        self.reset()

    def reset(self):
        self.count = np.zeros(2, dtype=int)
        self.cooldown = 0

    def step(self, proba):
        if self.cooldown > 0:
            self.cooldown -= 1
            return None
        self.count = np.where(np.asarray(proba[1:]) > self.threshold, self.count + 1, 0)
        if self.count.max() < self.dwell:
            return None
        command = int(np.argmax(self.count)) + 1
        self.count[:] = 0
        self.cooldown = self.refractory
        return command


def run_trigger(trigger, probabilities, times):
    trigger.reset()
    commands = []
    for proba, time in zip(probabilities, times):
        command = trigger.step(proba)
        if command is not None:
            commands.append((float(time), command))
    return commands


def score_commands(commands, events, duration, grace=1.0, states=STATES):
    tasks = [(e.onset, e.onset + e.duration + grace, states[e.label]) for e in events
             if states.get(e.label, 0) > 0]
    hits = wrong = 0
    delays, used = [], set()
    for start, stop, label in tasks:
        inside = [(t, c) for t, c in commands if start <= t < stop]
        if not inside:
            continue
        used.update(inside)
        t, c = inside[0]
        if c == label:
            hits += 1
            delays.append(t - start)
        else:
            wrong += 1
    false = [x for x in commands if x not in used]
    task_time = sum(min(stop, duration) - start for start, stop, _ in tasks)
    rest_minutes = max(duration - task_time, 1e-9) / 60
    return {"tasks": len(tasks), "hits": hits, "wrong": wrong, "false": len(false),
            "rest_minutes": rest_minutes, "delays": delays}
