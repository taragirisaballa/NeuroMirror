import asyncio
import json
import math
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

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
SESSION_COMMANDS = ("fault", "decoder", "hardening", "driver", "hand")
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


def describe(lanes):
    session = lanes[0].session
    cal, task = session.calibration, session.task
    low, high = task.bounds
    decoders = []
    for name in DECODERS:
        hardening = name != "kalman refit"
        decoders.append({"id": name, "label": DECODER_LABELS[name], "hardening": hardening,
                         "offline_r2": {"plain": cal.offline_r2(name),
                                        "hardened": cal.offline_r2(name, True) if hardening else None}})
    return {"type": "session", "protocol": PROTOCOL, "seed": cal.seed, "dt": DT,
            "workspace": {"low": [float(x) for x in low], "high": [float(x) for x in high]},
            "grid": {"n": task.n, "spacing": float(task.spacing), "hold": task.hold_steps * DT,
                     "timeout": task.timeout_steps * DT, "targets": [[float(x), float(y)] for x, y in task.targets]},
            "units": cal.n_units, "decoders": decoders,
            "faults": [{"id": key, "label": label} for key, label in FAULT_LABELS.items()],
            "lanes": [{"commands": [[step, command] for step, command in lane.session.commands
                                    if command["type"] != "hand"]} for lane in lanes]}


class Live:
    def __init__(self, make_calibration, seed=0, grid=4, decoder="wiener", hardened=False, speed=1.0, paused=False,
                 realtime=False, clock=time.monotonic):
        self.make_calibration, self.clock, self.realtime = make_calibration, clock, realtime
        self.promoted = False
        self.config = {"seed": seed, "grid": grid, "decoder": decoder, "hardened": hardened, "driver": "simulated",
                       "race": None}
        self.calibrations = {}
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

    async def load(self, config):
        cal = await self.calibration(config["seed"], config["grid"])
        lanes = [Timeline(Session(cal, config["decoder"], config["hardened"], config["driver"]))]
        if config["race"]:
            lanes.append(Timeline(Session(cal, config["race"]["decoder"], config["race"]["hardened"])))
        self.lanes, self.config = lanes, config
        self.pacer.reset(self.clock())
        self.changed.set()

    def state(self):
        step = self.lanes[0].session.steps if self.lanes else 0
        return {"type": "state", "step": step, "paused": self.paused, "speed": self.pacer.speed,
                "loading": self.loading}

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
                if len(self.lanes) > 1 and kind in ("driver", "hand"):
                    raise RequestError("a race is between simulated users; reset without race to drive")
                targets = range(len(self.lanes)) if lane is None and kind == "fault" else [lane or 0]
                try:
                    for i in targets:
                        self.lanes[i].command(command)
                except ValueError as error:
                    raise RequestError(str(error)) from None
            elif kind == "pause":
                self.paused = True
                self.broadcast(self.state())
            elif kind == "resume":
                self.paused = False
                self.pacer.reset(self.clock())
                self.changed.set()
                self.broadcast(self.state())
            elif kind == "step":
                if not self.paused:
                    raise RequestError("pause before stepping")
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
                if "race" in message:
                    race = message["race"]
                    if race is not None:
                        if not isinstance(race, dict) or not isinstance(race.get("hardened", False), bool):
                            raise RequestError("race needs {decoder, hardened} or null")
                        race = {"decoder": race.get("decoder"), "hardened": race.get("hardened", False)}
                    config["race"] = race
                for lane in [config] + ([config["race"]] if config["race"] else []):
                    if lane["decoder"] not in DECODERS or (lane["hardened"] and lane["decoder"] == "kalman refit"):
                        raise RequestError(f"no decoder {lane['decoder']!r} with hardening {lane['hardened']}")
                if config["race"] and config["driver"] == "human":
                    raise RequestError("a race is between simulated users; reset without race to drive")
                try:
                    await self.load(config)
                except Exception as error:
                    self.broadcast(self.state())
                    raise RequestError(f"calibration failed: {error}") from None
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
