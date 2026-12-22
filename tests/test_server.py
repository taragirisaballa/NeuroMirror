import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from neuromirror.server import Pacer, create_app
from neuromirror.simulator import DECODERS, FAULTS, Calibration, Session
from test_closed_loop import tuned_encoder

CALIBRATIONS = {}


def make_calibration(seed, grid):
    if (seed, grid) not in CALIBRATIONS:
        cal = Calibration(tuned_encoder(), seed=seed, grid=grid, seconds=60, held_out=20)
        cal.prepare()
        CALIBRATIONS[seed, grid] = cal
    return CALIBRATIONS[seed, grid]


@pytest.fixture
def server():
    with TestClient(create_app(make_calibration, paused=True)) as client:
        with client.websocket_connect("/live") as ws:
            hello = [ws.receive_json(), ws.receive_json()]
            yield client, ws, hello


def plain(frame):
    return {k: v for k, v in frame.items() if k not in ("type", "timing")}


def step(ws, n=1):
    frames = []
    for _ in range(n):
        ws.send_json({"type": "step"})
        frames.append(ws.receive_json())
    return frames


def test_a_new_connection_gets_the_session_and_the_state(server):
    _, _, (session, state) = server
    assert session["type"] == "session" and session["protocol"] == 1 and session["dt"] == 0.02
    assert session["grid"]["n"] == 4 and len(session["grid"]["targets"]) == 16
    assert session["grid"]["hold"] == pytest.approx(0.44) and session["grid"]["timeout"] == pytest.approx(10.0)
    assert session["workspace"] == {"low": [-0.06, 0.0], "high": [0.06, 0.12]}
    assert [d["id"] for d in session["decoders"]] == list(DECODERS)
    assert [d["hardening"] for d in session["decoders"]] == [True, True, False]
    assert session["decoders"][2]["offline_r2"]["hardened"] is None
    assert [f["id"] for f in session["faults"]] == list(FAULTS)
    assert session["units"] == 60 and session["commands"] == []
    assert state == {"type": "state", "step": 0, "paused": True, "speed": 1.0, "loading": False}


def test_the_frames_the_server_sends_are_the_engines_frames(server):
    _, ws, _ = server
    commands = {3: {"type": "fault", "id": "random-units", "on": True}, 7: {"type": "hardening", "on": True},
                12: {"type": "decoder", "name": "kalman"}}
    sent = []
    for k in range(20):
        if k in commands:
            ws.send_json(commands[k])
        sent += step(ws)
    engine = Session(make_calibration(0, 4))
    expected = []
    for k in range(20):
        if k in commands:
            engine.command(commands[k])
        expected.append(engine.step())
    assert [plain(f) for f in sent] == expected
    assert all(f["type"] == "frame" for f in sent)
    assert set(sent[0]["timing"]) == {"user", "encoder", "faults", "decoder", "task", "late"}
    assert sent[3]["commands"] == [commands[3]] and sent[3]["faults"] == ["random-units"]


def test_history_is_the_same_frames_again_and_leaves_the_session_alone(server):
    _, ws, _ = server
    ws.send_json({"type": "fault", "id": "delay", "on": True})
    live = step(ws, 30)
    ws.send_json({"type": "history", "first": 5, "last": 25})
    history = ws.receive_json()
    assert history["type"] == "history"
    assert history["frames"] == [plain(f) for f in live[4:25]]
    assert step(ws)[0]["step"] == 31


def test_rewinding_pauses_and_replays_from_that_step(server):
    _, ws, _ = server
    ws.send_json({"type": "fault", "id": "top-units", "on": True})
    live = step(ws, 40)
    ws.send_json({"type": "rewind", "step": 15})
    session, state = ws.receive_json(), ws.receive_json()
    assert session["type"] == "session" and session["commands"] == [[0, {"type": "fault", "id": "top-units", "on": True}]]
    assert state["step"] == 15 and state["paused"]
    assert [plain(f) for f in step(ws, 5)] == [plain(f) for f in live[15:20]]


@pytest.mark.parametrize("request_, words", [
    ({"type": "teleport"}, "unknown request"),
    ({"type": "fault", "id": "nope", "on": True}, "fault needs an id"),
    ({"type": "decoder", "name": "kalman refit"}, "no hardened version"),
    ({"type": "history", "first": 1, "last": 99}, "first and last"),
    ({"type": "history", "first": 1.5, "last": 2}, "whole number"),
    ({"type": "speed", "value": 20}, "speed must be"),
    ({"type": "speed", "value": True}, "must be a number"),
    ({"type": "rewind", "step": -1}, "step must be"),
    ({"type": "reset", "grid": 40}, "grid must be"),
    ({"type": "reset", "decoder": "kalman refit", "hardened": True}, "no decoder"),
    ([1, 2], "JSON object"),
])
def test_bad_requests_get_an_error_and_change_nothing(server, request_, words):
    _, ws, _ = server
    before = step(ws, 2)
    ws.send_json({"type": "hardening", "on": True})
    ws.send_json(request_)
    error = ws.receive_json()
    assert error["type"] == "error" and words in error["message"] and error["request"] == request_
    after = step(ws)[0]
    assert after["step"] == before[-1]["step"] + 1 and after["hardened"]


def test_text_that_is_not_json_or_not_text_gets_an_error(server):
    _, ws, _ = server
    ws.send_text("{nope")
    assert ws.receive_json()["message"] == "not valid JSON"
    ws.send_bytes(b"\x00")
    assert ws.receive_json()["message"] == "send JSON as text"
    ws.send_text(json.dumps({"type": "speed", "value": float("nan")}))
    assert "must be a number" in ws.receive_json()["message"]
    assert step(ws)[0]["step"] == 1


def test_stepping_needs_a_pause_and_running_sends_every_step_in_order(server):
    _, ws, _ = server
    ws.send_json({"type": "speed", "value": 8})
    assert ws.receive_json()["speed"] == 8.0
    ws.send_json({"type": "resume"})
    assert ws.receive_json()["paused"] is False
    ws.send_json({"type": "step"})
    seen, error = [], None
    while len(seen) < 120:
        message = ws.receive_json()
        if message["type"] == "error":
            error = message
        else:
            seen.append(message["step"])
    assert error and "pause" in error["message"]
    assert seen == list(range(1, 121))
    ws.send_json({"type": "pause"})
    while (message := ws.receive_json())["type"] != "state":
        pass
    assert message["paused"] and message["step"] >= 120


def test_reset_recalibrates_for_a_new_seed_and_every_client_sees_it(server):
    client, ws, _ = server
    with client.websocket_connect("/live") as other:
        other.receive_json(), other.receive_json()
        ws.send_json({"type": "reset", "seed": 3, "grid": 6})
        for socket in (ws, other):
            messages = [socket.receive_json() for _ in range(3)]
            assert [m["type"] for m in messages] == ["state", "session", "state"]
            assert messages[0]["loading"] and not messages[2]["loading"]
            assert messages[1]["seed"] == 3 and messages[1]["grid"]["n"] == 6
            assert messages[2]["step"] == 0
        ws.send_json({"type": "fault", "id": "packet-loss", "on": True})
        ws.send_json({"type": "step"})
        mine, theirs = ws.receive_json(), other.receive_json()
        assert mine == theirs and mine["faults"] == ["packet-loss"]
        engine = Session(make_calibration(3, 6))
        engine.command({"type": "fault", "id": "packet-loss", "on": True})
        assert plain(mine) == engine.step()


def test_the_pacer_runs_steps_on_schedule_and_resyncs_after_a_long_stall():
    pacer = Pacer(0.02, speed=1.0, now=10.0)
    assert pacer.due(10.0) == 0 and pacer.deadline() == pytest.approx(10.02)
    assert pacer.due(10.059) == 2
    pacer.ran()
    pacer.ran()
    assert pacer.due(10.059) == 0 and pacer.deadline() == pytest.approx(10.06)
    assert pacer.due(10.5) == 23
    assert pacer.due(15.0) == 1
    pacer.ran()
    assert pacer.due(15.0) == 0 and pacer.deadline() == pytest.approx(15.02)
    pacer.reset(20.0, speed=4.0)
    assert pacer.due(20.1) == 20 and pacer.deadline() == pytest.approx(20.005)
    assert np.isclose(pacer.speed, 4.0)


def test_a_failed_calibration_tells_everyone_loading_stopped():
    def broken(seed, grid):
        if seed == 9:
            raise RuntimeError("no data")
        return make_calibration(seed, grid)

    with TestClient(create_app(broken, paused=True)) as client:
        with client.websocket_connect("/live") as ws, client.websocket_connect("/live") as other:
            for socket in (ws, other):
                socket.receive_json(), socket.receive_json()
            ws.send_json({"type": "reset", "seed": 9})
            assert [ws.receive_json()["loading"], ws.receive_json()["loading"]] == [True, False]
            error = ws.receive_json()
            assert error["type"] == "error" and "no data" in error["message"]
            assert [other.receive_json()["loading"], other.receive_json()["loading"]] == [True, False]
            ws.send_json({"type": "reset", "seed": 0})
            assert [m["type"] for m in (ws.receive_json(), ws.receive_json())] == ["session", "state"]
            ws.send_json({"type": "step"})
            assert ws.receive_json()["step"] == 1


def test_a_browser_can_take_the_wheel(server):
    _, ws, _ = server
    ws.send_json({"type": "driver", "name": "human"})
    ws.send_json({"type": "hand", "move": [0.002, 0.0]})
    ws.send_json({"type": "hand", "move": [0.0, 0.001]})
    frame = step(ws)[0]
    assert frame["driver"] == "human" and frame["intended"] == pytest.approx([0.1, 0.05])
    assert frame["commands"] == [{"type": "driver", "name": "human"}]
    ws.send_json({"type": "hand", "move": [0.5, 9]})
    assert "hand needs move" in ws.receive_json()["message"]
    ws.send_json({"type": "rewind", "step": 1})
    session = ws.receive_json()
    assert session["commands"] == [[0, {"type": "driver", "name": "human"}]]
    ws.receive_json()
    ws.send_json({"type": "reset", "driver": "human"})
    ws.receive_json()
    state = ws.receive_json()
    assert state["step"] == 0
    assert step(ws)[0]["driver"] == "human"
