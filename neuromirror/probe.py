import json
import os
from collections import deque
from pathlib import Path

import numpy as np

from neuromirror.simulator import MAX_SPEED

DT = 0.02
CENTER = np.array([0.0, 0.06])
HALF_SCREEN = 0.06
HALF_WIDTH = 0.01
EDGE = 0.015
HOLD_S = 0.44
TIMEOUT_S = 5.0
MIN_REACH_M = 0.02
GRID = 4
JITTER_M = 0.005
ONSET_SPEED = 0.05
EARLIEST_ONSET_S = 0.1
TARGET_JUMP_DEG = 45.0
CURSOR_JUMP_M = 0.015
CURSOR_JUMP_AT = 1 / 3
JUMP_SHARE = 0.25
FORMAT = "neuromirror probe session 1"
SESSIONS = Path("data/twin/sessions")
EVENTS = (None, "target jump", "cursor jump")

BLOCKS = (
    ("warm-up", 20, {}),
    ("baseline", 60, {"jumps": True}),
    ("gain", 40, {"gain": 0.6}),
    ("gain washout", 20, {}),
    ("rotation", 50, {"rotation": 30.0}),
    ("rotation washout", 20, {}),
    ("lag", 30, {"lag": 0.1}),
    ("lag washout", 15, {}),
    ("slow cursor", 40, {"gain": 0.15}),
)


def rotation(degrees):
    a = np.radians(degrees)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def inside_screen(point, margin=EDGE):
    return bool(np.all(np.abs(point - CENTER) <= HALF_SCREEN - margin))


def next_target(here, rng):
    while True:
        cell = (rng.integers(GRID, size=2) - (GRID - 1) / 2) * (2 * HALF_SCREEN / GRID)
        inner = HALF_SCREEN - EDGE
        target = np.clip(CENTER + cell + rng.uniform(-JITTER_M, JITTER_M, size=2), CENTER - inner, CENTER + inner)
        if np.hypot(*(target - here)) >= MIN_REACH_M:
            return target


def jumped(here, target, side):
    for s in (side, -side):
        moved = here + rotation(s * TARGET_JUMP_DEG) @ (target - here)
        if inside_screen(moved):
            return s, moved
    return side, None


def schedule(seed=0, scale=1.0, blocks=BLOCKS, hand_limit=MAX_SPEED):
    rng = np.random.default_rng(seed)
    here = CENTER.copy()
    trials = []
    for block, count, settings in blocks:
        n = max(1, int(round(count * scale)))
        events = [0] * n
        if settings.get("jumps"):
            k = int(round(n * JUMP_SHARE))
            events = [int(e) for e in rng.permutation([1] * k + [2] * k + [0] * (n - 2 * k))]
        for i in range(n):
            event = EVENTS[events[i]]
            while True:
                target = next_target(here, rng)
                side = float(rng.choice([-1.0, 1.0]))
                side, moved = jumped(here, target, side) if event == "target jump" else (side, None)
                if event != "target jump" or moved is not None:
                    break
            trial = {"block": block, "gain": settings.get("gain", 1.0), "rotation": settings.get("rotation", 0.0),
                     "lag": settings.get("lag", 0.0), "hand limit": hand_limit, "start": here.tolist(),
                     "target": target.tolist(),
                     "event": event, "side": side, "jumped target": None if moved is None else moved.tolist()}
            trials.append(trial)
            here = np.array(trial["jumped target"] or trial["target"])
    return trials


class ProbeGame:
    def __init__(self, trials, dt=DT):
        self.trials, self.dt = list(trials), dt
        self.bounds = (CENTER - HALF_SCREEN, CENTER + HALF_SCREEN)
        self.hold_steps, self.timeout_steps = int(round(HOLD_S / dt)), int(round(TIMEOUT_S / dt))
        self.earliest = int(round(EARLIEST_ONSET_S / dt))
        self.lags = [int(round(t["lag"] / dt)) for t in self.trials]
        self.commands = deque(maxlen=max(self.lags, default=0) + 1)
        self.cursor = np.array(self.trials[0]["start"], dtype=float) if self.trials else CENTER.copy()
        self.index = self.steps = 0
        self.outcomes = []
        self.log = {"cursor": [], "target": [], "command": [], "applied": [], "trial": [], "event": []}
        if self.trials:
            self.begin()

    @property
    def done(self):
        return self.index >= len(self.trials)

    def begin(self):
        trial = self.trials[self.index]
        self.target = np.array(trial["target"], dtype=float)
        self.reach_start = self.cursor.copy()
        self.trial_steps = self.held = 0
        self.jump_step = None

    def finish(self, acquired):
        self.outcomes.append({"first": self.steps - self.trial_steps, "last": self.steps, "acquired": acquired,
                              "jump step": self.jump_step})
        self.index += 1
        if not self.done:
            self.begin()

    def step(self, command):
        if self.done:
            raise RuntimeError("the probe game is over")
        trial = self.trials[self.index]
        command = np.asarray(command, dtype=float)
        if command.shape != (2,) or not np.all(np.isfinite(command)):
            command = np.zeros(2)
        self.log["cursor"].append(self.cursor.copy())
        self.log["target"].append(self.target.copy())
        self.log["command"].append(command.copy())
        self.log["trial"].append(self.index)
        limit = trial.get("hand limit")
        speed = np.hypot(*command)
        self.commands.append(command * (limit / speed) if limit is not None and speed > limit else command)
        lag = self.lags[self.index]
        source = self.commands[-1 - lag] if len(self.commands) > lag else np.zeros(2)
        applied = trial["gain"] * rotation(trial["rotation"]) @ source
        self.log["applied"].append(applied)
        self.cursor = np.clip(self.cursor + self.dt * applied, *self.bounds)
        event = 0
        if self.jump_step is None and trial["event"] == "target jump":
            if self.trial_steps >= self.earliest and np.hypot(*command) > ONSET_SPEED:
                self.target = np.array(trial["jumped target"], dtype=float)
                self.jump_step, event = self.steps, 1
        elif self.jump_step is None and trial["event"] == "cursor jump":
            reach = np.array(trial["target"]) - self.reach_start
            distance = np.hypot(*reach)
            if distance > 0:
                along = reach / distance
                if (self.cursor - self.reach_start) @ along >= CURSOR_JUMP_AT * distance:
                    side = trial["side"] * np.array([-along[1], along[0]])
                    self.cursor = np.clip(self.cursor + CURSOR_JUMP_M * side, *self.bounds)
                    self.jump_step, event = self.steps, 2
        self.log["event"].append(event)
        self.steps += 1
        self.trial_steps += 1
        self.held = self.held + 1 if np.all(np.abs(self.cursor - self.target) < HALF_WIDTH) else 0
        if self.held >= self.hold_steps:
            self.finish(True)
        elif self.trial_steps >= self.timeout_steps:
            self.finish(False)

    def session(self, device=None):
        steps = {k: np.asarray(v).tolist() for k, v in self.log.items()}
        return {"format": FORMAT, "dt": self.dt, "device": device or {}, "trials": self.trials,
                "outcomes": self.outcomes, "steps": steps}


def number_of(path, prefix):
    parts = Path(path).name.split("-")
    if len(parts) == 2 and parts[0] == prefix and parts[1].endswith(".json") and parts[1][:-5].isdigit():
        return int(parts[1][:-5])
    return None


def next_path(folder, prefix="probe"):
    folder = Path(folder)
    taken = [n for n in (number_of(p, prefix) for p in folder.glob(f"{prefix}-*.json")) if n is not None]
    return folder / f"{prefix}-{max(taken, default=0) + 1}.json"


class LiveProbe:
    kind = "probe"

    def __init__(self, trials=None, folder=SESSIONS, dt=DT):
        self.game = ProbeGame(schedule(0) if trials is None else trials, dt)
        self.folder = Path(folder)
        self.moved = np.zeros(2)
        self.commands, self.timing = [], {}
        self.messages, self.sizes = 0, []
        self.pending_messages, self.pending_sizes = 0, []
        self.paused_trials = set()
        self.saved = self.save_error = None

    @property
    def steps(self):
        return self.game.steps

    @property
    def done(self):
        return self.game.done

    def command(self, command):
        from neuromirror.simulator import check as check_command

        if not isinstance(command, dict) or command.get("type") != "hand":
            raise ValueError("a probe game only takes hand moves")
        command = check_command(command)
        move = np.array(command["move"])
        self.moved = self.moved + move
        self.pending_messages += 1
        size = float(np.hypot(*move))
        if size > 0:
            self.pending_sizes.append(size)

    def pause(self):
        if not self.done and self.game.steps > 0:
            self.paused_trials.add(self.game.index)

    def resume(self):
        self.moved = np.zeros(2)
        self.pending_messages, self.pending_sizes = 0, []

    def device(self):
        seconds = self.game.steps * self.game.dt
        return {"input": "live", "hand messages per second": self.messages / seconds if seconds else None,
                "median move m": float(np.median(self.sizes)) if self.sizes else None}

    def session(self):
        return {**self.game.session(self.device()), "paused trials": sorted(self.paused_trials)}

    def save(self):
        if not self.done:
            raise ValueError("the probe game isn't over yet")
        if self.saved is None:
            path = next_path(self.folder)
            try:
                save(self.session(), path)
            except Exception as error:
                self.save_error = f"could not save the session to {path}: {error}"
            else:
                self.saved, self.save_error = path, None
        return self.saved

    def step(self):
        if self.done:
            raise RuntimeError("the probe game is over")
        velocity, self.moved = self.moved / self.game.dt, np.zeros(2)
        self.messages += self.pending_messages
        self.sizes += self.pending_sizes
        self.pending_messages, self.pending_sizes = 0, []
        trials = len(self.game.outcomes)
        self.game.step(velocity)
        event = EVENTS[self.game.log["event"][-1]]
        outcome = None
        if len(self.game.outcomes) > trials:
            outcome = "acquired" if self.game.outcomes[-1]["acquired"] else "timeout"
        if self.done:
            self.save()
        return {"step": self.game.steps, "time": self.game.steps * self.game.dt,
                "cursor": [float(x) for x in self.game.cursor],
                "target": None if self.done else [float(x) for x in self.game.target],
                "trial": min(self.game.index + 1, len(self.game.trials)), "trials": len(self.game.trials),
                "hold": 0.0 if self.done else self.game.held / self.game.hold_steps, "event": event,
                "outcome": outcome, "done": self.done, "saved": None if self.saved is None else str(self.saved),
                "save error": self.save_error}


def play(user, trials, max_steps=None, device=None):
    game = ProbeGame(trials, dt=user.dt)
    limit = max_steps if max_steps is not None else len(trials) * game.timeout_steps
    while not game.done and game.steps < limit:
        game.step(user.step(game.cursor, game.target, bounds=game.bounds))
    return game.session(device)


def arrays(session):
    out = {k: np.array(v) for k, v in session["steps"].items()}
    for k in ("cursor", "target", "command", "applied"):
        out[k] = out[k].reshape(-1, 2)
    return out


def complete(session):
    return len(session["outcomes"]) == len(session["trials"])


def check(session, tolerance=1e-9):
    found = session.get("format") if isinstance(session, dict) else None
    if found != FORMAT:
        raise ValueError(f"not a probe session: format {found!r}")
    try:
        return replay_check(session, tolerance)
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError(f"not a complete probe session file: {error!r}") from None


def replay_check(session, tolerance):
    paused = session.get("paused trials", [])
    if not isinstance(paused, list) or not all(isinstance(i, int) and not isinstance(i, bool)
                                               and 0 <= i < len(session["trials"]) for i in paused):
        raise ValueError("the session's paused trials must be trial numbers from its game")
    logged = arrays(session)
    game = ProbeGame(session["trials"], dt=session["dt"])
    for command in logged["command"]:
        if game.done:
            raise ValueError("the session's log goes on after its game ended")
        game.step(command)
    again = arrays(game.session())
    for key in ("cursor", "target", "applied", "trial", "event"):
        if len(again[key]) != len(logged[key]) or not np.allclose(again[key], logged[key], atol=tolerance, rtol=0):
            raise ValueError(f"the session's {key} log does not match its commands")
    if game.outcomes != session["outcomes"]:
        raise ValueError("the session's trial outcomes do not match its commands")
    return True


def save(session, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        part.write_text(json.dumps(session))
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def load(path):
    session = json.loads(Path(path).read_text())
    check(session)
    return session
