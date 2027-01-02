import asyncio
import json
import math
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from neuromirror.electrodes import NEURONS, make_neurons
from neuromirror.keyboard import LAYOUT_LABELS, check_typing
from neuromirror.loop_faults import DT, FAULT_LABELS, FAULTS
from neuromirror.playback import GRID, REPLAY_DECODERS, SOURCES, ReplaySession
from neuromirror import twin
from neuromirror.probe import HALF_WIDTH, HOLD_S, SESSIONS, TIMEOUT_S, LiveProbe
from neuromirror.realtime import promote_current_thread
from neuromirror.simulator import (DECODER_LABELS, DECODERS, DRIVERS, MAX_SPEED, Calibration, Session,
                                   Timeline, advance, snapshot)

PROTOCOL = 1
PORT = 8770
MAX_HISTORY = 3000
SPEEDS = (0.25, 8.0)
GRIDS = (2, 10)
RESYNC_S = 1.0
CLIENT_BACKLOG = 500
SESSION_COMMANDS = ("fault", "decoder", "hardening", "driver", "hand", "source")
MODES = ("simulate", "replay", "probe", "test")
TIMED = ("probe", "test")
HISTORY_SLICE = 50
TRAINING = Path("data/twin")
TRAINING_DEVICES = ("trackpad", "mouse", "none")
HAND = {"meters per pixel": twin.DEVICES["trackpad"]["pixel"], "limit": MAX_SPEED}
GAME_NAME = re.compile(r"probe-[0-9]+")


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


class GameLane:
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
            "trials": len(game.trials), "hand": HAND, "lanes": lane_commands(lanes)}


def describe_test(lanes):
    test = lanes[0].session
    session = test.session
    cal, task = session.calibration, session.task
    low, high = task.bounds
    return {"type": "session", "protocol": PROTOCOL, "mode": "test", "seed": cal.seed, "dt": DT,
            "workspace": {"low": [float(x) for x in low], "high": [float(x) for x in high]},
            "grid": describe_grid(session), "keyboard": describe_keyboard(session),
            "units": cal.n_units, "condition": test.condition, "measure": twin.measure(test.condition),
            "decoder": {"id": session.decoder, "label": DECODER_LABELS[session.decoder]},
            "faults": [{"id": key, "label": FAULT_LABELS[key]} for key in session.faults.active],
            "seconds": test.limit * DT, "hand": HAND, "prediction": test.prediction, "lanes": lane_commands(lanes)}


def describe_grid(session):
    task = session.task
    if session.typing is not None:
        return None
    return {"n": task.n, "spacing": float(task.spacing), "hold": task.hold_steps * DT,
            "timeout": task.timeout_steps * DT, "targets": [[float(x), float(y)] for x, y in task.targets]}


def describe_keyboard(session):
    task = session.task
    if session.typing is None:
        return None
    return {**session.typing, "hold": task.hold_steps * DT, "repeat": task.repeat_steps * DT, "size": float(task.size),
            "keys": [{"label": label, "center": [float(x) for x in center], "size": [float(2 * x) for x in half]}
                     for label, center, half in zip(task.labels, task.targets, task.halves)]}


def describe(lanes):
    session = lanes[0].session
    if session.kind == "replay":
        return describe_replay(lanes)
    if session.kind == "probe":
        return describe_probe(lanes)
    if session.kind == "test":
        return describe_test(lanes)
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
            "grid": describe_grid(session), "keyboard": describe_keyboard(session),
            "layouts": [{"id": key, "label": label} for key, label in LAYOUT_LABELS.items()],
            "units": cal.n_units, "decoders": decoders, "adapting": session.adapting,
            "neurons": cal.neurons, "neuron_choices": [{"id": key, "label": label} for key, label in NEURONS.items()],
            "faults": [spec.describe(key) for key, spec in FAULTS.items() if cal.has_array or not spec.needs_array],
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
            "faults": [spec.describe(key) for key, spec in FAULTS.items() if not spec.needs_user],
            "lanes": lane_commands(lanes)}


class Live:
    def __init__(self, make_calibration, seed=0, grid=4, decoder="wiener", hardened=False, speed=1.0, paused=False,
                 realtime=False, clock=time.monotonic, make_recording=None, mode="simulate", adapting=False, typing=None,
                 sessions=SESSIONS, probe_trials=None, training=TRAINING, make_twin=None, condition="wiener",
                 test_seconds=twin.SESSION_S, neurons="mc-rtt"):
        self.make_calibration, self.make_recording, self.sessions = make_calibration, make_recording, Path(sessions)
        self.probe_trials, self.training, self.make_twin = probe_trials, Path(training), make_twin
        self.test_seconds = test_seconds
        self.clock, self.realtime = clock, realtime
        self.promoted = False
        self.config = {"mode": mode, "seed": seed, "grid": grid, "decoder": decoder, "hardened": hardened,
                       "driver": "simulated", "source": "recording", "race": None, "adapting": adapting,
                       "typing": None if typing is None else check_typing(typing),
                       "condition": condition, "prediction": None, "neurons": neurons}
        self.fitting, self.fit_task, self.cancel = None, None, threading.Event()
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
        self.cancel.set()
        if self.fit_task:
            await asyncio.gather(self.fit_task, return_exceptions=True)
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass

    async def calibration(self, seed, grid, neurons="mc-rtt"):
        key = (seed, grid, neurons)
        if key not in self.calibrations:
            self.loading = True
            self.broadcast(self.state())
            try:
                self.calibrations[key] = await asyncio.to_thread(self.make_calibration, seed, grid, neurons)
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
            self.lanes, self.config = [GameLane(LiveProbe(self.probe_trials, self.sessions))], config
            self.paused = True
            self.pacer.reset(self.clock(), 1.0)
            self.changed.set()
            return
        if config["mode"] == "test":
            cal = await self.calibration(config["seed"], twin.SETUPS[config["condition"]][1])
            test = twin.LiveTest(cal, config["condition"], self.sessions, self.test_seconds, config["prediction"])
            self.lanes, self.config = [GameLane(test)], config
            self.paused = True
            self.pacer.reset(self.clock(), 1.0)
            self.changed.set()
            return
        cal = await self.calibration(config["seed"], config["grid"],
                                     config["neurons"] if config["mode"] == "simulate" else "mc-rtt")
        race = [config["race"]] if config["race"] else []
        if config["mode"] == "replay":
            rec = await self.load_recording(cal)
            lanes = [Timeline(ReplaySession(rec, cal, lane["decoder"], lane["hardened"], config["source"]))
                     for lane in [config] + race]
        else:
            lanes = [Timeline(Session(cal, config["decoder"], config["hardened"], config["driver"], config["adapting"],
                                      config["typing"]))]
            lanes += [Timeline(Session(cal, lane["decoder"], lane["hardened"], adapting=config["adapting"],
                                       typing=config["typing"]))
                      for lane in race]
        self.lanes, self.config = lanes, config
        self.pacer.reset(self.clock())
        self.changed.set()

    def state(self):
        step = self.lanes[0].session.steps if self.lanes else 0
        done = self.lanes[0].session.done if self.lanes else False
        state = {"type": "state", "step": step, "paused": self.paused, "speed": self.pacer.speed,
                 "loading": self.loading, "done": done, "fitting": self.fitting}
        if self.timed and self.lanes:
            game = self.lanes[0].session
            state.update({"saved": None if game.saved is None else str(game.saved), "save error": game.save_error})
        return state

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
    def timed(self):
        return self.config["mode"] in TIMED

    def ended(self):
        if self.config["mode"] == "probe":
            return "the probe game is over; reset to play again"
        if self.config["mode"] == "test":
            return "the test is over; reset to play again"
        return "the replay has reached the end of the recording; rewind or reset"

    def pause(self):
        if self.timed and not self.paused:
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
            elif kind in ("step", "speed", "history", "rewind") and self.timed:
                raise RequestError(f"a {'probe game' if self.config['mode'] == 'probe' else 'test'} runs in real "
                                   "time at normal speed: it can't be stepped, sped up, replayed or rewound")
            elif kind == "resume":
                if self.lanes[0].session.done:
                    raise RequestError(self.ended())
                if self.timed and self.fitting:
                    raise RequestError("a twin is being made, and it would slow the game down; wait until it's done")
                for lane in self.lanes:
                    if hasattr(lane.session, "resume"):
                        lane.session.resume()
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
            elif kind == "save":
                if not self.timed or not self.lanes[0].session.done:
                    raise RequestError("only a finished probe game or test can be saved")
                game = self.lanes[0].session
                if game.save() is None:
                    self.broadcast(self.state())
                    raise RequestError(game.save_error)
                self.broadcast(self.state())
            elif kind == "twins":
                self.send(websocket, {"type": "twins", **self.library()})
            elif kind == "twin":
                self.start_fit(message)
            elif kind == "reset":
                config = dict(self.config)
                for key, choices in (("mode", MODES), ("source", SOURCES), ("condition", twin.SETUPS),
                                     ("neurons", NEURONS)):
                    if key in message:
                        if not isinstance(message[key], str) or message[key] not in choices:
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
                if "typing" in message:
                    try:
                        config["typing"] = None if message["typing"] is None else check_typing(message["typing"])
                    except ValueError as error:
                        raise RequestError(str(error)) from None
                if config["typing"] is not None and config["mode"] != "simulate":
                    raise RequestError(f"{config['mode']} mode has no keyboard: reset with typing null")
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
                if config["race"] and config["mode"] in TIMED:
                    raise RequestError(f"a {'probe game' if config['mode'] == 'probe' else 'test'} has one player; "
                                       "reset with race null")
                config["prediction"] = None
                if config["mode"] == "test":
                    if config["adapting"]:
                        raise RequestError("a test has no simulated user to adapt: reset with adapting false")
                    if message.get("report") is not None:
                        report = self.game_file(message["report"], "-twin")
                        try:
                            config["prediction"] = twin.prediction_for(report, config["condition"])
                        except (OSError, ValueError, KeyError) as error:
                            raise RequestError(f"can't use the twin report {message['report']}: {error}") from None
                        seed = config["prediction"]["calibration seed"]
                        if "seed" in message and message["seed"] != seed:
                            raise RequestError(f"that twin's predictions were made with seed {seed}")
                        config["seed"] = seed
                elif message.get("report") is not None:
                    raise RequestError("only a test checks a twin report")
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
            if self.timed and not self.clients and not self.paused:
                self.pause()

    def game_file(self, name, suffix=""):
        if not isinstance(name, str) or not GAME_NAME.fullmatch(name):
            raise RequestError("name a probe game like \"probe-1\"")
        path = self.sessions / f"{name}{suffix}.json"
        if not path.exists():
            raise RequestError(f"there's no {path}" + ("; make a twin from that game first" if suffix else ""))
        return path

    def library(self):
        out = twin.library(self.sessions)
        out["training"] = {device: (self.training / f"{device}.npz").exists() for device in TRAINING_DEVICES}
        out["fitting"] = self.fitting
        return out

    def start_fit(self, message):
        if self.make_twin is None:
            raise RequestError("this server can't make twins")
        if self.fitting:
            raise RequestError(f"a twin is already being made from {self.fitting['session']}")
        if self.timed and not self.paused:
            raise RequestError("pause the game before making a twin: it would slow the game down")
        path = self.game_file(message.get("session"))
        device = message.get("device", "trackpad")
        if device not in TRAINING_DEVICES:
            raise RequestError(f"device must be one of {list(TRAINING_DEVICES)}")
        training = self.training / f"{device}.npz"
        if not training.exists():
            raise RequestError(f"there's no trained twin for a {device} ({training}); "
                               f"make one with: neuromirror twin train --device {device}")
        self.fitting = {"session": message["session"], "device": device, "done": 0, "total": None}
        self.broadcast({"type": "twin", "status": "started", **self.fitting})
        self.broadcast(self.state())
        self.fit_task = asyncio.create_task(self.fit(path, training))

    async def fit(self, path, training):
        loop = asyncio.get_running_loop()
        last = [0.0]

        def progress(done, total):
            now = time.monotonic()
            if done == total or now - last[0] >= 0.5:
                last[0] = now
                loop.call_soon_threadsafe(self.progressed, done, total)

        name = self.fitting["session"]
        try:
            result, out = await asyncio.to_thread(self.make_twin, path, training, self.config["seed"], progress,
                                                  self.cancel)
        except twin.Cancelled:
            message = {"type": "twin", "status": "stopped", "session": name}
        except Exception as error:
            message = {"type": "twin", "status": "failed", "session": name, "message": str(error)}
        else:
            message = {"type": "twin", "status": "done", "session": name, "path": str(out), "report": result}
        self.fitting = None
        self.broadcast(message)
        self.broadcast(self.state())

    def progressed(self, done, total):
        if self.fitting is not None:
            self.fitting.update(done=done, total=total)
            self.broadcast({"type": "twin", "status": "running", **self.fitting})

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


def mc_rtt_twin(path=None, workers=None):
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool

    from neuromirror import mc_rtt

    workers = workers or max(1, (os.cpu_count() or 2) - 1)

    def make(session, training, calibration_seed, progress, cancel):
        pool = ProcessPoolExecutor(workers, initializer=twin.start_worker,
                                   initargs=(path or mc_rtt.PATH, calibration_seed))
        try:
            return twin.fit_session(session, training, pool, calibration_seed=calibration_seed, progress=progress,
                                    cancel=cancel)
        except BrokenProcessPool:
            raise RuntimeError("the twin's worker processes stopped; the server's log says why (run the server "
                               "from the NeuroMirror folder, so they find data/ and results/)") from None
        finally:
            if cancel.is_set():
                twin.stop_workers(pool)
            else:
                pool.shutdown()

    return make


def mc_rtt_calibrations(path=None, array_path=None):
    from neuromirror import mc_rtt

    encoders = {"mc-rtt": mc_rtt.fit_encoder(path or mc_rtt.PATH)}

    def make(seed, grid, neurons="mc-rtt"):
        if neurons not in encoders:
            encoders[neurons] = make_neurons(neurons, path, array_path)
        cal = Calibration(encoders[neurons], seed=seed, grid=grid, neurons=neurons)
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
