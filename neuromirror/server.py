import asyncio
import json
import math
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from neuromirror.playback import GRID, REPLAY_DECODERS, SOURCES, ReplaySession
from neuromirror.probe import HALF_WIDTH, HOLD_S, SESSIONS, TIMEOUT_S, LiveProbe
from neuromirror.realtime import promote_current_thread
from neuromirror.simulator import (DECODER_LABELS, DECODERS, DRIVERS, DT, FAULT_LABELS, Calibration, Session, Timeline,
                                   advance, snapshot)

PROTOCOL = 1
PORT = 8770
MAX_HISTORY = 3000
SPEEDS = (0.25, 8.0)
GRIDS = (2, 10)
RESYNC_S = 1.0
CLIENT_BACKLOG = 500
SESSION_COMMANDS = ("fault", "decoder", "hardening", "driver", "hand", "source")
MODES = ("simulate", "replay", "probe")
HISTORY_SLICE = 50


class Pacer:
    def __init__(self, dt, speed=1.0, now=0.0):
        self.dt = dt
        self.reset(now, speed)

    def reset(self, now, speed=None):
        if speed is not None:
            self.speed = speed
        self.start, self.done = now, 0

    def deadline(self):
        return self.start + (self.done + 1) * self.dt / self.speed

    def due(self, now):
        behind = int((now - self.start) * self.speed / self.dt + 1e-9) - self.done
        if behind * self.dt / self.speed > RESYNC_S:
            self.start, self.done = now - self.dt / self.speed, 0
            return 1
        return max(behind, 0)

    def ran(self):
        self.done += 1


class RequestError(ValueError):
    pass


def number(message, key, kind=int):
    value = message.get(key)
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or (kind is int and value != int(value))):
        raise RequestError(f"{key} must be a number" if kind is float else f"{key} must be a whole number")
    return kind(value)


def lane_commands(lanes):
    return [{"commands": [[step, command] for step, command in lane.session.commands if command["type"] != "hand"]}
            for lane in lanes]


class ProbeLane:
    def __init__(self, session):
        self.session = session

    def command(self, command):
        self.session.command(command)

    def step(self):
        return self.session.step()


def describe_probe(lanes):
    game = lanes[0].session.game
    low, high = game.bounds
    return {"type": "session", "protocol": PROTOCOL, "mode": "probe", "dt": game.dt,
            "workspace": {"low": [float(x) for x in low], "high": [float(x) for x in high]},
            "target": {"size": 2 * HALF_WIDTH, "hold": HOLD_S, "timeout": TIMEOUT_S},
            "trials": len(game.trials), "lanes": lane_commands(lanes)}


def describe(lanes):
    session = lanes[0].session
    if session.kind == "replay":
        return describe_replay(lanes)
    if session.kind == "probe":
        return describe_probe(lanes)
    cal, task = session.calibration, session.task
    low, high = task.bounds
    decoders = []
    for name in DECODERS:
        hardening = name != "kalman refit"
        decoders.append({"id": name, "label": DECODER_LABELS[name], "hardening": hardening,
                         "offline_r2": {"plain": cal.offline_r2(name),
                                        "hardened": cal.offline_r2(name, True) if hardening else None}})
    return {"type": "session", "protocol": PROTOCOL, "mode": "simulate", "seed": cal.seed, "dt": DT,
            "workspace": {"low": [float(x) for x in low], "high": [float(x) for x in high]},
            "grid": {"n": task.n, "spacing": float(task.spacing), "hold": task.hold_steps * DT,
                     "timeout": task.timeout_steps * DT, "targets": [[float(x), float(y)] for x, y in task.targets]},
            "units": cal.n_units, "decoders": decoders, "adapting": session.adapting,
            "faults": [{"id": key, "label": label} for key, label in FAULT_LABELS.items()],
            "lanes": lane_commands(lanes)}


def describe_replay(lanes):
    session = lanes[0].session
    rec, cal = session.recording, session.calibration
    low, high = rec.grid.bounds
    decoders = [{"id": name, "label": DECODER_LABELS[name], "hardening": True,
                 "offline_r2": {source: {"plain": rec.offline_r2(session.chain(name, False, source)),
                                         "hardened": rec.offline_r2(session.chain(name, True, source))}
                                for source in SOURCES}}
                for name in REPLAY_DECODERS]
    return {"type": "session", "protocol": PROTOCOL, "mode": "replay", "seed": cal.seed, "dt": DT,
            "workspace": {"low": [float(x) for x in low], "high": [float(x) for x in high]},
            "grid": {"n": rec.grid.n, "spacing": float(rec.grid.spacing),
                     "targets": [[float(x), float(y)] for x, y in rec.grid.targets]},
            "recording": {"start": rec.split * DT, "steps": len(rec.counts) - rec.split},
            "units": rec.n_units, "decoders": decoders, "sources": list(SOURCES),
            "faults": [{"id": key, "label": label} for key, label in FAULT_LABELS.items()],
            "lanes": lane_commands(lanes)}


class Live:
    def __init__(self, make_calibration, seed=0, grid=4, decoder="wiener", hardened=False, speed=1.0, paused=False,
                 realtime=False, clock=time.monotonic, make_recording=None, mode="simulate", adapting=False,
                 sessions=SESSIONS, probe_trials=None):
        self.make_calibration, self.make_recording, self.sessions = make_calibration, make_recording, sessions
        self.probe_trials = probe_trials
        self.clock, self.realtime = clock, realtime
        self.promoted = False
        self.config = {"mode": mode, "seed": seed, "grid": grid, "decoder": decoder, "hardened": hardened,
                       "driver": "simulated", "source": "recording", "race": None, "adapting": adapting}
        self.calibrations, self.recording, self.scored = {}, None, set()
        self.lanes = []
        self.paused, self.loading = paused, False
        self.pacer = Pacer(DT, speed, clock())
        self.clients = {}
        self.changed = asyncio.Event()
        self.task = None

    async def start(self):
        if self.realtime:
            self.promoted = promote_current_thread(DT, 0.005, DT)
        await self.load(self.config)
        self.task = asyncio.create_task(self.run())

    async def stop(self):
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass

    async def calibration(self, seed, grid):
        key = (seed, grid)
        if key not in self.calibrations:
            self.loading = True
            self.broadcast(self.state())
            try:
                self.calibrations[key] = await asyncio.to_thread(self.make_calibration, seed, grid)
            finally:
                self.loading = False
        return self.calibrations[key]

    async def load_recording(self, cal):
        if self.recording is None or cal not in self.scored:
            self.loading = True
            self.broadcast(self.state())
            try:
                if self.recording is None:
                    self.recording = await asyncio.to_thread(self.make_recording)
                await asyncio.to_thread(describe_replay, [Timeline(ReplaySession(self.recording, cal))])
                self.scored.add(cal)
            finally:
                self.loading = False
        return self.recording

    async def load(self, config):
        if config["mode"] == "probe":
            self.lanes, self.config = [ProbeLane(LiveProbe(self.probe_trials, self.sessions))], config
            self.paused = True
            self.pacer.reset(self.clock(), 1.0)
            self.changed.set()
            return
        cal = await self.calibration(config["seed"], config["grid"])
        race = [config["race"]] if config["race"] else []
        if config["mode"] == "replay":
            rec = await self.load_recording(cal)
            lanes = [Timeline(ReplaySession(rec, cal, lane["decoder"], lane["hardened"], config["source"]))
                     for lane in [config] + race]
        else:
            lanes = [Timeline(Session(cal, config["decoder"], config["hardened"], config["driver"], config["adapting"]))]
            lanes += [Timeline(Session(cal, lane["decoder"], lane["hardened"], adapting=config["adapting"]))
                      for lane in race]
        self.lanes, self.config = lanes, config
        self.pacer.reset(self.clock())
        self.changed.set()

    def state(self):
        step = self.lanes[0].session.steps if self.lanes else 0
        done = self.lanes[0].session.done if self.lanes else False
        return {"type": "state", "step": step, "paused": self.paused, "speed": self.pacer.speed,
                "loading": self.loading, "done": done}

    def broadcast(self, message):
        text = json.dumps(message)
        for websocket, queue in list(self.clients.items()):
            if queue.full():
                self.clients.pop(websocket)
                while not queue.empty():
                    queue.get_nowait()
                queue.put_nowait(None)
            else:
                queue.put_nowait(text)

    def send(self, websocket, message):
        queue = self.clients.get(websocket)
        if queue is not None and not queue.full():
            queue.put_nowait(json.dumps(message))

    def advance(self, late):
        for lane, timeline in enumerate(self.lanes):
            frame = timeline.step()
            self.broadcast({"type": "frame", "lane": lane, **frame,
                            "timing": {**timeline.session.timing, "late": late}})
        if self.lanes[0].session.done:
            self.paused = True
            self.broadcast(self.state())

    @property
    def probing(self):
        return self.config["mode"] == "probe"

    def ended(self):
        if self.probing:
            return "the probe game is over; reset to play again"
        return "the replay has reached the end of the recording; rewind or reset"

    def pause(self):
        if self.probing and not self.paused:
            self.lanes[0].session.pause()
        self.paused = True
        self.broadcast(self.state())

    async def run(self):
        while True:
            if self.paused or self.loading or not self.lanes:
                self.changed.clear()
                await self.changed.wait()
                continue
            now = self.clock()
            if self.pacer.due(now) <= 0:
                self.changed.clear()
                try:
                    await asyncio.wait_for(self.changed.wait(), max(self.pacer.deadline() - now, 0.0))
                except asyncio.TimeoutError:
                    pass
                continue
            late = max(now - self.pacer.deadline(), 0.0) * 1000
            self.pacer.ran()
            self.advance(late)
            await asyncio.sleep(0)

    async def handle(self, websocket, message):
        try:
            if not isinstance(message, dict):
                raise RequestError("a request must be a JSON object")
            kind = message.get("type")
            if self.loading:
                raise RequestError("a new calibration is loading; try again in a few seconds")
            if kind in SESSION_COMMANDS:
                command = {k: v for k, v in message.items() if k != "lane"}
                lane = number(message, "lane") if "lane" in message else None
                if lane is not None and not 0 <= lane < len(self.lanes):
                    raise RequestError(f"lane must be between 0 and {len(self.lanes) - 1}")
                if len(self.lanes) > 1 and kind in ("driver", "hand") and self.config["mode"] == "simulate":
                    raise RequestError("a race is between simulated users; reset without race to drive")
                targets = range(len(self.lanes)) if lane is None and kind == "fault" else [lane or 0]
                try:
                    for i in targets:
                        self.lanes[i].command(command)
                except ValueError as error:
                    raise RequestError(str(error)) from None
            elif kind == "pause":
                self.pause()
            elif kind in ("step", "speed", "history", "rewind") and self.probing:
                raise RequestError("a probe game runs in real time at normal speed: it can't be stepped, sped up, "
                                   "replayed or rewound")
            elif kind == "resume":
                if self.lanes[0].session.done:
                    raise RequestError(self.ended())
                if self.probing:
                    self.lanes[0].session.resume()
                self.paused = False
                self.pacer.reset(self.clock())
                self.changed.set()
                self.broadcast(self.state())
            elif kind == "step":
                if not self.paused:
                    raise RequestError("pause before stepping")
                if self.lanes[0].session.done:
                    raise RequestError(self.ended())
                self.advance(0.0)
            elif kind == "speed":
                value = number(message, "value", float)
                if not SPEEDS[0] <= value <= SPEEDS[1]:
                    raise RequestError(f"speed must be between {SPEEDS[0]} and {SPEEDS[1]}")
                self.pacer.reset(self.clock(), value)
                self.changed.set()
                self.broadcast(self.state())
            elif kind == "history":
                first, last = number(message, "first"), number(message, "last")
                steps = self.lanes[0].session.steps
                if not 1 <= first <= last <= steps:
                    raise RequestError(f"first and last must satisfy 1 <= first <= last <= {steps}")
                if last - first + 1 > MAX_HISTORY:
                    raise RequestError(f"at most {MAX_HISTORY} frames per request")
                lanes = [await self.history(timeline, first, last) for timeline in list(self.lanes)]
                self.send(websocket, {"type": "history", "lanes": lanes})
            elif kind == "rewind":
                step = number(message, "step")
                steps = self.lanes[0].session.steps
                if not 0 <= step <= steps:
                    raise RequestError(f"step must be between 0 and {steps}")
                for timeline in self.lanes:
                    timeline.rewind(step)
                self.paused = True
                self.broadcast(describe(self.lanes))
                self.broadcast(self.state())
            elif kind == "reset":
                config = dict(self.config)
                for key, choices in (("mode", MODES), ("source", SOURCES)):
                    if key in message:
                        if message[key] not in choices:
                            raise RequestError(f"{key} must be one of {list(choices)}")
                        config[key] = message[key]
                if config["mode"] == "replay" and self.make_recording is None:
                    raise RequestError("this server has no recording to replay")
                for key in ("seed", "grid"):
                    if key in message:
                        config[key] = number(message, key)
                if not GRIDS[0] <= config["grid"] <= GRIDS[1]:
                    raise RequestError(f"grid must be between {GRIDS[0]} and {GRIDS[1]}")
                if "decoder" in message:
                    config["decoder"] = message["decoder"]
                if "hardened" in message:
                    if not isinstance(message["hardened"], bool):
                        raise RequestError("hardened must be true or false")
                    config["hardened"] = message["hardened"]
                if "driver" in message:
                    if message["driver"] not in DRIVERS:
                        raise RequestError(f"driver must be one of {list(DRIVERS)}")
                    config["driver"] = message["driver"]
                if "adapting" in message:
                    if not isinstance(message["adapting"], bool):
                        raise RequestError("adapting must be true or false")
                    config["adapting"] = message["adapting"]
                if "race" in message:
                    race = message["race"]
                    if race is not None:
                        if not isinstance(race, dict) or not isinstance(race.get("hardened", False), bool):
                            raise RequestError("race needs {decoder, hardened} or null")
                        race = {"decoder": race.get("decoder"), "hardened": race.get("hardened", False)}
                    config["race"] = race
                decoders = REPLAY_DECODERS if config["mode"] == "replay" else DECODERS
                for lane in [config] + ([config["race"]] if config["race"] else []):
                    if lane["decoder"] not in decoders or (lane["hardened"] and lane["decoder"] == "kalman refit"):
                        raise RequestError(f"no {config['mode']} decoder {lane['decoder']!r} "
                                           f"with hardening {lane['hardened']}")
                if config["driver"] == "human" and config["mode"] == "replay":
                    raise RequestError("a replay has no driver: the recording's hand is fixed")
                if config["adapting"] and config["mode"] == "replay":
                    raise RequestError("a replay has no simulated user to adapt: reset with adapting false")
                if config["race"] and config["driver"] == "human":
                    raise RequestError("a race is between simulated users; reset without race to drive")
                if config["race"] and config["mode"] == "probe":
                    raise RequestError("a probe game has one player; reset with race null")
                try:
                    await self.load(config)
                except Exception as error:
                    self.broadcast(self.state())
                    raise RequestError(f"loading failed: {error}") from None
                self.broadcast(describe(self.lanes))
                self.broadcast(self.state())
            else:
                raise RequestError(f"unknown request type {kind!r}")
        except RequestError as error:
            self.send(websocket, {"type": "error", "message": str(error), "request": message})

    async def history(self, timeline, first, last):
        start = max(s for s in list(timeline.snapshots) if s <= first - 1)
        session = snapshot(timeline.snapshots[start])
        commands = list(timeline.session.commands)
        frames = []
        while session.steps < last:
            out = advance(session, min(session.steps + HISTORY_SLICE, last), commands)
            frames += [frame for frame in out if frame["step"] >= first]
            await asyncio.sleep(0)
        return frames

    async def connect(self, websocket):
        await websocket.accept()
        queue = asyncio.Queue(CLIENT_BACKLOG)
        self.clients[websocket] = queue
        self.send(websocket, describe(self.lanes))
        self.send(websocket, self.state())
        sender = asyncio.create_task(self.forward(websocket, queue))
        try:
            while True:
                received = await websocket.receive()
                if received["type"] == "websocket.disconnect":
                    break
                text = received.get("text")
                if text is None:
                    self.send(websocket, {"type": "error", "message": "send JSON as text", "request": None})
                    continue
                try:
                    message = json.loads(text)
                except json.JSONDecodeError:
                    self.send(websocket, {"type": "error", "message": "not valid JSON", "request": text})
                    continue
                await self.handle(websocket, message)
        except WebSocketDisconnect:
            pass
        finally:
            self.clients.pop(websocket, None)
            sender.cancel()
            if self.probing and not self.clients and not self.paused:
                self.pause()

    async def forward(self, websocket, queue):
        try:
            while True:
                text = await queue.get()
                if text is None:
                    await websocket.close(code=1013, reason="too far behind")
                    return
                await websocket.send_text(text)
        except Exception:
            return


def create_app(make_calibration, **config):
    live = Live(make_calibration, **config)

    @asynccontextmanager
    async def lifespan(app):
        await live.start()
        yield
        await live.stop()

    app = FastAPI(lifespan=lifespan)
    app.state.live = live

    @app.websocket("/live")
    async def endpoint(websocket: WebSocket):
        await live.connect(websocket)

    return app


def mc_rtt_calibrations(path=None):
    from neuromirror import mc_rtt

    encoder = mc_rtt.fit_encoder(path or mc_rtt.PATH)

    def make(seed, grid):
        cal = Calibration(encoder, seed=seed, grid=grid)
        cal.prepare()
        return cal

    return make


def mc_rtt_recording(path=None):
    from neuromirror import mc_rtt
    from neuromirror.playback import Recording

    def make():
        rec = Recording.from_nwb(path or mc_rtt.PATH)
        rec.prepare()
        return rec

    return make
