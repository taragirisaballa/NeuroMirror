import copy
import json
import math
from collections import deque
from pathlib import Path

import numpy as np

from neuromirror.closed_loop import ClosedLoop
from neuromirror.keyboard import DELETE, TypingTask, characters_per_minute, check_typing, phrase_order
from neuromirror.kinematics import Chain, KalmanFilter, RunningNormalizer, SilenceGuard, WienerFilter, r2
from neuromirror.live_decoder import HALFLIFE
from neuromirror.loop_faults import DT, FAULTS, FaultSet, check_fault, ranked_units
from neuromirror.refit import refit
from neuromirror.tasks import GridTask, bitrate, grid_sequence
from neuromirror.user import SimulatedUser

START = (0.0, 0.06)
WORKSPACE = 0.12
MAX_SPEED = 0.44
ADAPT_S = 15.0
CALIBRATION_S = 300
HELD_OUT_S = 120
REFIT_S = 300
TARGETS = 20000
WARM_BINS = 50
WINDOW_S = 60
USER_FILE = Path("results/simulated_user.json")

MODELS = {"wiener": lambda: WienerFilter(history=10, alpha=10.0), "kalman": KalmanFilter}
DECODERS = ("wiener", "kalman", "kalman refit")
VARIANTS = (("wiener", False), ("wiener", True), ("kalman", False), ("kalman", True), ("kalman refit", False))
DRIVERS = ("simulated", "human")
MAX_MOVE = 1.0

DECODER_LABELS = {"wiener": "Wiener filter, 200 ms", "kalman": "Kalman filter", "kalman refit": "ReFIT Kalman filter"}


def user_params(path=USER_FILE):
    return {**json.loads(Path(path).read_text())["parameters"], "max_speed": MAX_SPEED}


def hand_session(encoder, seed, grid, seconds, params, decoder=None):
    rng = np.random.default_rng(seed)
    loop = ClosedLoop(SimulatedUser(dt=DT, rng=rng, **params), encoder.live(rng),
                      GridTask(grid_sequence(seed, grid, TARGETS), n=grid, spacing=WORKSPACE / grid, dt=DT), START,
                      decoder=decoder)
    return loop.run(int(seconds / DT))


class Calibration:
    def __init__(self, encoder, seed=0, grid=4, params=None, seconds=CALIBRATION_S, held_out=HELD_OUT_S,
                 neurons="mc-rtt"):
        self.encoder, self.seed, self.grid, self.neurons = encoder, seed, grid, neurons
        self.params = params if params is not None else user_params()
        self.log = hand_session(encoder, 100 + seed, grid, seconds, self.params)
        self.held = hand_session(encoder, 200 + seed, grid, held_out, self.params)
        self.n_units = self.log["counts"].shape[1]
        self._models, self._chains, self._offline = {}, {}, {}

    def model(self, name):
        if name not in self._models:
            counts, intended = self.log["counts"], self.log["intended"]
            if name == "kalman refit":
                original = self.model("kalman")
                closed = hand_session(self.encoder, 400 + self.seed, self.grid, REFIT_S, self.params,
                                      decoder=original.live())
                self._models[name] = refit(MODELS["kalman"], closed, WORKSPACE / self.grid / 2)
            else:
                self._models[name] = MODELS[name]().fit([counts], [intended])
        return self._models[name]

    def chain(self, name, hardened=False):
        key = (name, hardened)
        if key not in self._chains:
            if not hardened:
                self._chains[key] = Chain(self.model(name))
            else:
                counts, intended = self.log["counts"], self.log["intended"]
                normalizer = RunningNormalizer(counts.mean(axis=0), counts.var(axis=0), HALFLIFE)
                fitted = MODELS[name]().fit([normalizer.run(counts)], [intended])
                self._chains[key] = Chain(fitted, normalizer, SilenceGuard(counts.mean(axis=0)), gaps=True)
        return self._chains[key]

    def offline_r2(self, name, hardened=False):
        key = (name, hardened)
        if key not in self._offline:
            predicted = self.chain(name, hardened).predict(self.held["counts"])
            self._offline[key] = float(r2(self.held["intended"], predicted))
        return self._offline[key]

    def ranking(self):
        return ranked_units(self.model("wiener"), self.log["counts"])

    def ceiling(self):
        return self.log["counts"].max(axis=0)

    @property
    def has_array(self):
        return hasattr(self.encoder, "channel")

    def prepare(self):
        return {f"{name}{', hardened' if hardened else ''}": self.offline_r2(name, hardened)
                for name, hardened in VARIANTS}

    def fitted(self):
        parts = [self, self.encoder, getattr(self.encoder, "model", None), *self._models.values()]
        for chain in self._chains.values():
            parts += [chain, chain.model, chain.normalizer, chain.guard]
        return [p for p in parts if p is not None]


class HumanUser:
    def __init__(self, max_speed=MAX_SPEED, dt=DT):
        self.max_speed, self.dt = max_speed, dt
        self.moved = np.zeros(2)
        self.last_estimate = self.last_aim = None

    def move(self, delta):
        self.moved = self.moved + np.asarray(delta, dtype=float)

    def step(self, cursor, target, bounds=None):
        velocity = self.moved / self.dt
        self.moved = np.zeros(2)
        speed = np.hypot(*velocity)
        if speed > self.max_speed:
            velocity = velocity * (self.max_speed / speed)
        self.last_estimate = np.asarray(cursor, dtype=float).copy()
        return velocity


def check(command):
    if not isinstance(command, dict):
        raise ValueError("a command must be a JSON object")
    kind = command.get("type")
    if kind == "fault":
        check_fault(command)
    elif kind == "decoder":
        if command.get("name") not in DECODERS:
            raise ValueError(f"decoder name must be one of {list(DECODERS)}")
    elif kind == "hardening":
        if not isinstance(command.get("on"), bool):
            raise ValueError("hardening needs on: true or false")
    elif kind == "driver":
        if command.get("name") not in DRIVERS:
            raise ValueError(f"driver name must be one of {list(DRIVERS)}")
    elif kind == "hand":
        move = command.get("move")
        if (not isinstance(move, (list, tuple)) or len(move) != 2
                or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                           and abs(x) <= MAX_MOVE for x in move)):
            raise ValueError(f"hand needs move: [dx, dy] in meters, each at most {MAX_MOVE}")
        return {"type": "hand", "move": [float(move[0]), float(move[1])]}
    else:
        raise ValueError(f"unknown command type {kind!r}")
    return dict(command)


class Session:
    def __init__(self, calibration, decoder="wiener", hardened=False, driver="simulated", adapting=False, typing=None):
        if decoder not in DECODERS or (hardened and decoder == "kalman refit"):
            raise ValueError(f"no decoder {decoder!r} with hardening {hardened}")
        if driver not in DRIVERS:
            raise ValueError(f"driver must be one of {list(DRIVERS)}")
        if not isinstance(adapting, bool):
            raise ValueError("adapting must be true or false")
        cal = self.calibration = calibration
        rng = np.random.default_rng(300 + cal.seed)
        self.adapting = adapting
        self.simulated = SimulatedUser(dt=DT, rng=rng, adapt=ADAPT_S if adapting else 0.0, **cal.params)
        self.human = HumanUser()
        self.driver = driver
        self.typing = None if typing is None else check_typing(typing)
        if self.typing is None:
            self.task = GridTask(grid_sequence(300 + cal.seed, cal.grid, TARGETS), n=cal.grid,
                                 spacing=WORKSPACE / cal.grid, dt=DT)
        else:
            phrase = self.typing["phrase"]
            self.task = TypingTask(phrase_order(300 + cal.seed) if phrase is None else [phrase] * TARGETS,
                                   self.typing["layout"], self.typing["hold"], self.typing["repeat"], dt=DT, start=START)
        self.faults = FaultSet()
        self.loop = ClosedLoop(self.user, cal.encoder.live(rng), self.task, START, fault=self.faults,
                               fault_rng=np.random.default_rng([cal.seed, 9]), keep_log=False)
        self.decoder, self.hardened = decoder, hardened
        self.loop.decoder = cal.chain(decoder, hardened).live()
        self.recent = deque(maxlen=WARM_BINS)
        self.queue, self.commands = [], []
        self.outcomes = deque()
        self.correct = self.wrong = self.timeouts = 0
        self.timing = {}

    kind = "simulate"

    @property
    def user(self):
        return self.human if self.driver == "human" else self.simulated

    @property
    def done(self):
        return self.task.done

    def shared(self):
        return self.calibration.fitted() + [self.task.sequence, self.task.targets]

    @property
    def steps(self):
        return self.loop.steps

    def command(self, command):
        command = check(command)
        if command["type"] == "fault" and FAULTS[command["id"]].needs_array and not self.calibration.has_array:
            raise ValueError(f"{command['id']} needs an electrode array: reset with other neurons")
        decoder, hardened = self.decoder, self.hardened
        for c in self.queue + [command]:
            decoder = c["name"] if c["type"] == "decoder" else decoder
            hardened = c["on"] if c["type"] == "hardening" else hardened
        if hardened and decoder == "kalman refit":
            raise ValueError("kalman refit has no hardened version")
        self.queue.append(command)

    def resume(self):
        self.queue = [c for c in self.queue if c["type"] != "hand"]

    def _apply(self, command):
        kind = command["type"]
        if kind == "fault":
            return self.faults.switch(command, self.calibration, self.calibration.seed, self.steps)
        if kind == "driver":
            if command["name"] == self.driver:
                return False
            self.driver = command["name"]
            if self.driver == "simulated":
                self.simulated.reset()
            self.loop.user = self.user
            return True
        decoder = command["name"] if kind == "decoder" else self.decoder
        hardened = command["on"] if kind == "hardening" else self.hardened
        if (decoder, hardened) == (self.decoder, self.hardened):
            return False
        live = self.calibration.chain(decoder, hardened).live()
        for counts, lost in self.recent:
            if lost:
                live.missing(np.zeros_like(counts))
            else:
                live.step(counts)
        self.loop.decoder, self.decoder, self.hardened = live, decoder, hardened
        return True

    def step(self):
        applied = []
        moves = [c["move"] for c in self.queue if c["type"] == "hand"]
        for command in self.queue:
            if command["type"] != "hand" and self._apply(command):
                self.commands.append((self.steps, command))
                applied.append(command)
        self.queue = []
        if moves and self.driver == "human":
            total = np.zeros(2)
            for move in moves:
                total = total + move
            total = np.clip(total, -MAX_MOVE, MAX_MOVE)
            self.human.move(total)
            self.commands.append((self.steps, {"type": "hand", "move": [float(total[0]), float(total[1])]}))
        before = len(self.task.trials)
        record = self.loop.step()
        self.timing = record["timing"]
        self.recent.append((record["counts"], record["lost"]))
        outcome = ended = None
        if len(self.task.trials) > before:
            trial = self.task.trials[-1]
            ended = trial["target"]
            if trial["selected"] is None:
                outcome, self.timeouts = "timeout", self.timeouts + 1
            elif trial["selected"] == trial["target"]:
                outcome, self.correct = "correct", self.correct + 1
            else:
                outcome, self.wrong = "wrong", self.wrong + 1
            self.outcomes.append((self.steps, outcome, trial.get("label")))
        window = int(WINDOW_S / DT)
        while self.outcomes and self.outcomes[0][0] <= self.steps - window:
            self.outcomes.popleft()
        return self.frame(record, outcome, ended, applied)

    def score(self):
        n = self.task.choices
        recent_correct = sum(o == "correct" for _, o, _ in self.outcomes)
        recent_wrong = sum(o == "wrong" for _, o, _ in self.outcomes)
        window = min(self.steps, int(WINDOW_S / DT)) * DT
        score = {"correct": self.correct, "wrong": self.wrong, "timed_out": self.timeouts,
                 "bits_per_second": bitrate(n, self.correct, self.wrong, self.steps * DT),
                 "recent_bits_per_second": bitrate(n, recent_correct, recent_wrong, window)}
        if self.typing is not None:
            deletes = sum(label == DELETE for _, _, label in self.outcomes)
            score["characters_per_minute"] = self.task.score()["characters per minute"]
            score["recent_characters_per_minute"] = characters_per_minute(len(self.outcomes), deletes, window)
        return score

    def frame(self, record, outcome, ended, commands=()):
        vector = lambda v: None if v is None else [float(v[0]), float(v[1])]
        extra = {}
        if self.typing is not None:
            task = self.task
            extra["typing"] = {"phrase": task.phrase, "typed": task.typed, "wanted": task.wanted, "errors": task.errors,
                               "phrases": task.index, "pressed": task.trials[-1]["label"] if outcome else None}
        return {"step": self.steps, "time": self.steps * DT, "driver": self.driver,
                "cursor": vector(self.loop.cursor), "believed": vector(self.user.last_estimate),
                "aim": vector(self.user.last_aim), "intended": vector(record["intended"]),
                "decoded": vector(record["decoded"]), "applied": vector(record["applied"]),
                "target": None if self.task.done else self.task.target_index,
                "held": self.task.cell, "hold": self.task.progress,
                "ended": ended, "outcome": outcome,
                "counts": [int(c) for c in record["counts"]], "lost": bool(record["lost"]),
                "faults": list(self.faults.active),
                "fault_levels": self.faults.levels(self.steps), "decoder": self.decoder, "hardened": self.hardened,
                "belief": self.simulated.belief() if self.driver == "simulated" else None,
                "commands": [dict(c) for c in commands], "score": self.score(), **extra}


def advance(session, until, commands):
    pending = deque((step, command) for step, command in commands if step >= session.steps)
    frames = []
    while session.steps < until:
        while pending and pending[0][0] == session.steps:
            session.command(pending.popleft()[1])
        frames.append(session.step())
    return frames


def rebuild(calibration, decoder, hardened, commands, until, adapting=False, typing=None):
    session = Session(calibration, decoder, hardened, adapting=adapting, typing=typing)
    advance(session, until, commands)
    return session


def snapshot(session):
    memo = {id(x): x for x in session.shared()}
    memo[id(session.commands)] = []
    return copy.deepcopy(session, memo)


class Timeline:
    def __init__(self, session, every=int(30 / DT)):
        self.session, self.every = session, every
        self.snapshots = {session.steps: snapshot(session)}

    def command(self, command):
        self.session.command(command)

    def step(self):
        frame = self.session.step()
        if self.session.steps % self.every == 0:
            self.snapshots[self.session.steps] = snapshot(self.session)
        return frame

    def at(self, step):
        if not 0 <= step <= self.session.steps:
            raise ValueError(f"step {step} is outside 0..{self.session.steps}")
        start = max(s for s in self.snapshots if s <= step)
        session = snapshot(self.snapshots[start])
        session.commands = [(s, c) for s, c in self.session.commands if s < start]
        advance(session, step, self.session.commands)
        return session

    def frames(self, first, last):
        if not 0 <= first <= last <= self.session.steps:
            raise ValueError(f"steps {first}..{last} are outside 0..{self.session.steps}")
        return advance(self.at(first), last, self.session.commands)

    def rewind(self, step):
        self.session = self.at(step)
        self.snapshots = {s: v for s, v in self.snapshots.items() if s <= step}
