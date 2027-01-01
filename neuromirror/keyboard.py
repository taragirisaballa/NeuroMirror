import numpy as np

SPACE, DELETE = "space", "delete"
WORKSPACE = 0.12
HOLD_S, REPEAT_S = 0.44, 1.0
HOLDS = (0.1, 3.0)
LONGEST = 80

LAYOUTS = {
    "qwerty": ((0, "qwertyuiop"), (0.5, "asdfghjkl"), (1.5, "zxcvbnm"), (0, ((SPACE, 7), (DELETE, 3)))),
    "opti-ii": ((0, "qkcgvj"), (0, (DELETE, "s", "i", "n", "d", SPACE)), (0, "wtheam"),
                (0, (SPACE, "u", "o", "r", "l", DELETE)), (0, "zbfypx")),
    "abcdef": ((0, "abcdefghij"), (0.5, "klmnopqrs"), (1.5, "tuvwxyz"), (0, ((SPACE, 7), (DELETE, 3)))),
}
LAYOUT_LABELS = {"qwerty": "QWERTY", "opti-ii": "OPTI-II", "abcdef": "ABCDEF"}
PHRASES = ("the quick brown fox jumps over the lazy dog", "imagine all the people living life in peace",
           "ask not what your country can do for you", "you must be the change you wish to see in the world",
           "when the sunlight strikes raindrops in the air", "i heard my friend is coming into town today",
           "i like when you sit with me and read the paper")


def key_grid(layout, size=None, center=(0.0, 0.06)):
    rows = [(offset, [key if isinstance(key, tuple) else (key, 1) for key in keys]) for offset, keys in LAYOUTS[layout]]
    width = max(offset + sum(w for _, w in keys) for offset, keys in rows)
    size = min(WORKSPACE / width, WORKSPACE / len(rows)) if size is None else size
    labels, centers, halves = [], [], []
    for r, (offset, keys) in enumerate(rows):
        x = offset
        for label, w in keys:
            labels.append(label)
            centers.append((center[0] + (x + w / 2 - width / 2) * size, center[1] + ((len(rows) - 1) / 2 - r) * size))
            halves.append((w * size / 2, size / 2))
            x += w
    return labels, np.array(centers), np.array(halves), size


def clean_phrase(text):
    if not isinstance(text, str):
        raise ValueError("a phrase must be text")
    phrase = " ".join(text.lower().split())
    if not 1 <= len(phrase) <= LONGEST or not all(c == " " or "a" <= c <= "z" for c in phrase):
        raise ValueError(f"a phrase is 1 to {LONGEST} letters and spaces")
    return phrase


def phrase_order(seed, count=5000, phrases=PHRASES):
    rng = np.random.default_rng([seed, 21])
    out = []
    while len(out) < count:
        block = [phrases[i] for i in rng.permutation(len(phrases))]
        if out and len(phrases) > 1 and block[0] == out[-1]:
            block = block[1:] + block[:1]
        out += block
    return out[:count]


def check_typing(typing):
    defaults = {"layout": "qwerty", "phrase": None, "hold": HOLD_S, "repeat": REPEAT_S}
    if not isinstance(typing, dict) or set(typing) - set(defaults):
        raise ValueError(f"typing is null or an object with any of {list(defaults)}")
    typing = {**defaults, **typing}
    if not isinstance(typing["layout"], str) or typing["layout"] not in LAYOUTS:
        raise ValueError(f"layout must be one of {list(LAYOUTS)}")
    for key in ("hold", "repeat"):
        value = typing[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not HOLDS[0] <= value <= HOLDS[1]:
            raise ValueError(f"{key} must be {HOLDS[0]} to {HOLDS[1]} seconds")
    if typing["phrase"] is not None:
        typing["phrase"] = clean_phrase(typing["phrase"])
    return typing


class TypingTask:
    def __init__(self, phrases, layout="qwerty", hold=HOLD_S, repeat=REPEAT_S, size=None, center=(0.0, 0.06), dt=0.02,
                 start=(0.0, 0.06)):
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {list(LAYOUTS)}")
        self.layout, self.sequence, self.dt = layout, list(phrases), dt
        self.labels, self.targets, self.halves, self.size = key_grid(layout, size, center)
        self.bounds = (np.asarray(center) - WORKSPACE / 2, np.asarray(center) + WORKSPACE / 2)
        self.hold_steps, self.repeat_steps = int(round(hold / dt)), int(round(repeat / dt))
        self.choices = len(set(self.labels))
        self.index = self.steps = self.trial_steps = self.held = 0
        self.cell, self.repeating = self.locate(start), True
        self.typed, self.deletes = "", 0
        self.trials = []
        self.target_index = self.nearest(self.wanted, np.asarray(start, dtype=float))

    @property
    def done(self):
        return self.index >= len(self.sequence)

    @property
    def phrase(self):
        return self.sequence[min(self.index, len(self.sequence) - 1)]

    @property
    def wanted(self):
        if not self.phrase.startswith(self.typed):
            return DELETE
        letter = self.phrase[len(self.typed)] if len(self.typed) < len(self.phrase) else DELETE
        return SPACE if letter == " " else letter

    @property
    def errors(self):
        right = 0
        while right < min(len(self.typed), len(self.phrase)) and self.typed[right] == self.phrase[right]:
            right += 1
        return len(self.typed) - right

    @property
    def target(self):
        return self.targets[self.target_index]

    @property
    def progress(self):
        return self.held / (self.repeat_steps if self.repeating else self.hold_steps)

    def nearest(self, label, cursor):
        keys = [i for i, name in enumerate(self.labels) if name == label]
        return min(keys, key=lambda i: np.hypot(*(self.targets[i] - cursor)))

    def locate(self, cursor):
        if not np.isfinite(cursor).all():
            return None
        inside = np.flatnonzero((np.abs(np.asarray(cursor) - self.targets) <= self.halves + 1e-12).all(axis=1))
        return int(inside[0]) if len(inside) else None

    def press(self, cell, cursor):
        label, right = self.labels[cell], self.labels[cell] == self.wanted
        self.trials.append({"target": cell if right else self.target_index, "selected": cell, "steps": self.trial_steps,
                            "end": self.steps, "label": label})
        self.trial_steps = 0
        if label == DELETE:
            self.deletes += 1
            self.typed = self.typed[:-1]
        else:
            self.typed += " " if label == SPACE else label
        if self.typed == self.phrase:
            self.index, self.typed = self.index + 1, ""
        if not self.done and self.labels[self.target_index] != self.wanted:
            self.target_index = self.nearest(self.wanted, cursor)

    def step(self, cursor):
        self.steps += 1
        if self.done:
            return None
        self.trial_steps += 1
        cell = self.locate(cursor)
        if cell is None or cell != self.cell:
            self.cell, self.held, self.repeating = cell, 0, False
        if cell is None:
            return None
        self.held += 1
        if self.progress >= 1:
            self.press(cell, np.asarray(cursor, dtype=float))
            self.held, self.repeating = 0, True
            return cell
        return None

    def score(self):
        right = sum(t["selected"] == t["target"] for t in self.trials)
        seconds = self.steps * self.dt
        return {"selections": len(self.trials), "correct": right, "wrong": len(self.trials) - right,
                "deletes": self.deletes, "phrases": self.index, "errors left": self.errors, "seconds": seconds,
                "characters per minute": characters_per_minute(len(self.trials), self.deletes, seconds)}


def characters_per_minute(selections, deletes, seconds):
    return 60 * max(selections - 2 * deletes, 0) / seconds if seconds > 0 else 0.0
