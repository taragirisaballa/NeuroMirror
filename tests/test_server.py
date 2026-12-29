import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from neuromirror import probe
from neuromirror.playback import Recording, ReplaySession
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
    return {k: v for k, v in frame.items() if k not in ("type", "timing", "lane")}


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
    assert session["units"] == 60 and session["lanes"] == [{"commands": []}]
    assert state == {"type": "state", "step": 0, "paused": True, "speed": 1.0, "loading": False, "done": False}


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
    assert history["lanes"] == [[plain(f) for f in live[4:25]]]
    assert step(ws)[0]["step"] == 31


def test_rewinding_pauses_and_replays_from_that_step(server):
    _, ws, _ = server
    ws.send_json({"type": "fault", "id": "top-units", "on": True})
    live = step(ws, 40)
    ws.send_json({"type": "rewind", "step": 15})
    session, state = ws.receive_json(), ws.receive_json()
    assert session["type"] == "session"
    assert session["lanes"][0]["commands"] == [[0, {"type": "fault", "id": "top-units", "on": True}]]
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
    ({"type": "reset", "decoder": "kalman refit", "hardened": True}, "no simulate decoder"),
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
    assert session["lanes"][0]["commands"] == [[0, {"type": "driver", "name": "human"}]]
    ws.receive_json()
    ws.send_json({"type": "reset", "driver": "human"})
    ws.receive_json()
    state = ws.receive_json()
    assert state["step"] == 0
    assert step(ws)[0]["driver"] == "human"


def race_step(ws, n=1):
    pairs = []
    for _ in range(n):
        ws.send_json({"type": "step"})
        pairs.append((ws.receive_json(), ws.receive_json()))
    return pairs


def start_race(ws, **race):
    ws.send_json({"type": "reset", "race": {"decoder": "kalman", **race}})
    session, state = ws.receive_json(), ws.receive_json()
    return session, state


def test_a_race_runs_two_decoders_from_the_same_start_and_faults_hit_both(server):
    _, ws, _ = server
    session, state = start_race(ws)
    assert len(session["lanes"]) == 2 and state["step"] == 0
    commands = {0: [{"type": "fault", "id": "random-units", "on": True}],
                10: [{"type": "hardening", "on": True, "lane": 1}],
                20: [{"type": "decoder", "name": "kalman refit", "lane": 0}]}
    pairs = []
    for k in range(30):
        for c in commands.get(k, []):
            ws.send_json(c)
        pairs += race_step(ws)
    assert all((a["lane"], b["lane"]) == (0, 1) and a["step"] == b["step"] == i + 1 for i, (a, b) in enumerate(pairs))
    engines = [Session(make_calibration(0, 4), "wiener"), Session(make_calibration(0, 4), "kalman")]
    expected = [[], []]
    for k in range(30):
        for c in commands.get(k, []):
            lanes = [c["lane"]] if "lane" in c else [0, 1]
            for lane in lanes:
                engines[lane].command({key: v for key, v in c.items() if key != "lane"})
        for lane in (0, 1):
            expected[lane].append(engines[lane].step())
    assert [plain(a) for a, _ in pairs] == expected[0] and [plain(b) for _, b in pairs] == expected[1]
    assert pairs[0][0]["faults"] == pairs[0][1]["faults"] == ["random-units"]
    assert pairs[29][0]["decoder"] == "kalman refit" and not pairs[29][0]["hardened"]
    assert pairs[29][1]["decoder"] == "kalman" and pairs[29][1]["hardened"]
    assert pairs[0][0]["intended"] == pairs[0][1]["intended"] and pairs[0][0]["target"] == pairs[0][1]["target"]
    assert pairs[29][0]["cursor"] != pairs[29][1]["cursor"]
    ws.send_json({"type": "history", "first": 3, "last": 12})
    history = ws.receive_json()
    assert history["lanes"] == [[plain(a) for a, _ in pairs[2:12]], [plain(b) for _, b in pairs[2:12]]]
    ws.send_json({"type": "rewind", "step": 15})
    session, state = ws.receive_json(), ws.receive_json()
    assert [len(lane["commands"]) for lane in session["lanes"]] == [1, 2] and state["step"] == 15
    assert [(plain(a), plain(b)) for a, b in race_step(ws, 3)] == [(plain(a), plain(b)) for a, b in pairs[15:18]]


@pytest.mark.parametrize("request_, words", [
    ({"type": "driver", "name": "human"}, "race is between simulated users"),
    ({"type": "hand", "move": [0.001, 0.0]}, "race is between simulated users"),
    ({"type": "decoder", "name": "kalman", "lane": 2}, "lane must be between 0 and 1"),
    ({"type": "hardening", "on": True, "lane": True}, "whole number"),
    ({"type": "reset", "driver": "human"}, "race is between simulated users"),
    ({"type": "reset", "race": {"decoder": "kalman refit", "hardened": True}}, "no simulate decoder"),
    ({"type": "reset", "race": "kalman"}, "race needs"),
])
def test_bad_race_requests_get_an_error(server, request_, words):
    _, ws, _ = server
    start_race(ws)
    ws.send_json(request_)
    error = ws.receive_json()
    assert error["type"] == "error" and words in error["message"]
    a, b = race_step(ws)[0]
    assert (a["lane"], b["lane"], a["step"]) == (0, 1, 1)


def test_reset_with_race_null_goes_back_to_one_lane(server):
    _, ws, _ = server
    start_race(ws)
    ws.send_json({"type": "reset", "race": None})
    session, _ = ws.receive_json(), ws.receive_json()
    assert len(session["lanes"]) == 1
    frame = step(ws)[0]
    assert frame["lane"] == 0 and frame["step"] == 1
    ws.send_json({"type": "driver", "name": "human"})
    assert step(ws)[0]["driver"] == "human"


def make_recording():
    log = make_calibration(0, 4).log
    return Recording(log["counts"], log["intended"], log["cursor"], log["cursor"], log["target"], fit_fraction=0.75)


@pytest.fixture
def replay():
    with TestClient(create_app(make_calibration, paused=True, make_recording=make_recording)) as client:
        with client.websocket_connect("/live") as ws:
            ws.receive_json(), ws.receive_json()
            ws.send_json({"type": "reset", "mode": "replay"})
            loading, session, state = ws.receive_json(), ws.receive_json(), ws.receive_json()
            yield ws, (loading, session, state)


def test_replay_mode_describes_the_recording(replay):
    ws, (loading, session, state) = replay
    assert loading["loading"] and not state["loading"] and not state["done"]
    assert session["mode"] == "replay" and session["units"] == 60 and session["sources"] == ["recording", "simulator"]
    assert session["recording"] == {"start": pytest.approx(45.0), "steps": 750}
    assert session["grid"]["n"] == 8 and len(session["grid"]["targets"]) == 64
    assert [d["id"] for d in session["decoders"]] == ["wiener", "kalman"]
    r2 = session["decoders"][0]["offline_r2"]
    assert set(r2) == {"recording", "simulator"} and all(0 < v["plain"] <= 1 for v in r2.values())
    ws.send_json({"type": "reset", "source": "simulator"})
    assert ws.receive_json()["type"] == "session"


def test_replay_frames_over_the_server_match_the_engine_in_both_lanes(replay):
    ws, _ = replay
    ws.send_json({"type": "reset", "race": {"decoder": "kalman", "hardened": True}})
    session, _ = ws.receive_json(), ws.receive_json()
    assert len(session["lanes"]) == 2
    commands = {3: [{"type": "fault", "id": "top-units", "on": True}], 8: [{"type": "source", "name": "simulator", "lane": 1}]}
    pairs = []
    for k in range(20):
        for c in commands.get(k, []):
            ws.send_json(c)
        pairs += race_step(ws)
    rec = make_recording()
    engines = [ReplaySession(rec, make_calibration(0, 4)), ReplaySession(rec, make_calibration(0, 4), "kalman", True)]
    expected = [[], []]
    for k in range(20):
        for c in commands.get(k, []):
            for lane in ([c["lane"]] if "lane" in c else [0, 1]):
                engines[lane].command({key: v for key, v in c.items() if key != "lane"})
        for lane in (0, 1):
            expected[lane].append(engines[lane].step())
    assert [plain(a) for a, _ in pairs] == expected[0] and [plain(b) for _, b in pairs] == expected[1]
    assert [a["counts"] == b["counts"] for a, b in pairs] == [True] * 20
    assert pairs[19][1]["source"] == "simulator" and pairs[19][0]["source"] == "recording"


def test_a_replay_pauses_at_the_end_of_the_recording(replay):
    ws, _ = replay
    for _ in range(749):
        ws.send_json({"type": "step"})
        ws.receive_json()
    ws.send_json({"type": "step"})
    last, state = ws.receive_json(), ws.receive_json()
    assert last["step"] == 750 and last["done"] and state["done"] and state["paused"]
    for request in ({"type": "step"}, {"type": "resume"}):
        ws.send_json(request)
        error = ws.receive_json()
        assert error["type"] == "error" and "end of the recording" in error["message"]
    ws.send_json({"type": "rewind", "step": 700})
    ws.receive_json(), ws.receive_json()
    assert step(ws)[0]["step"] == 701


@pytest.mark.parametrize("request_, words", [
    ({"type": "driver", "name": "human"}, "no driver"),
    ({"type": "hand", "move": [0.001, 0.0]}, "no driver"),
    ({"type": "decoder", "name": "kalman refit"}, "replay decodes with"),
    ({"type": "source", "name": "dream"}, "source name must be one of"),
    ({"type": "reset", "decoder": "kalman refit"}, "no replay decoder"),
    ({"type": "reset", "driver": "human"}, "no driver"),
    ({"type": "reset", "mode": "dream"}, "mode must be one of"),
    ({"type": "reset", "source": "dream"}, "source must be one of"),
])
def test_bad_replay_requests_get_an_error(replay, request_, words):
    ws, _ = replay
    ws.send_json(request_)
    error = ws.receive_json()
    assert error["type"] == "error" and words in error["message"]
    assert step(ws)[0]["step"] == 1


def test_simulate_mode_refuses_a_source_and_a_server_without_a_recording_refuses_replay(server):
    _, ws, _ = server
    ws.send_json({"type": "source", "name": "simulator"})
    assert ws.receive_json()["type"] == "error"
    ws.send_json({"type": "reset", "mode": "replay"})
    error = ws.receive_json()
    assert error["type"] == "error" and "no recording" in error["message"]


def test_reset_can_make_the_simulated_user_adapt_in_one_lane_or_a_race(server):
    _, ws, (session, _) = server
    assert session["adapting"] is False
    ws.send_json({"type": "reset", "adapting": True})
    session, _ = ws.receive_json(), ws.receive_json()
    assert session["adapting"] is True
    sent = step(ws, 60)
    engine = Session(make_calibration(0, 4), adapting=True)
    assert [plain(f) for f in sent] == [engine.step() for _ in range(60)]
    assert sent[-1]["belief"]["gain"] != [[1.0, 0.0], [0.0, 1.0]]
    session, _ = start_race(ws)
    assert session["adapting"] is True
    assert all(f["belief"] is not None for pair in race_step(ws, 3) for f in pair)


def test_adapting_must_be_true_or_false_and_a_replay_refuses_it(server, replay):
    _, ws, _ = server
    ws.send_json({"type": "reset", "adapting": "yes"})
    assert "adapting must be true or false" in ws.receive_json()["message"]
    replay_ws, _ = replay
    replay_ws.send_json({"type": "reset", "adapting": True})
    assert "no simulated user to adapt" in replay_ws.receive_json()["message"]


SHORT_GAME = [{"block": "baseline", "gain": 1.0, "rotation": 0.0, "lag": 0.0, "hand limit": 0.44, "start": start,
               "target": target, "event": None, "side": 1.0, "jumped target": None}
              for start, target in (([0.0, 0.06], [0.03, 0.06]), ([0.03, 0.06], [0.03, 0.09]))]


@pytest.fixture
def probing(tmp_path):
    app = create_app(make_calibration, mode="probe", sessions=tmp_path, probe_trials=SHORT_GAME)
    with TestClient(app) as client:
        with client.websocket_connect("/live") as ws:
            hello = [ws.receive_json(), ws.receive_json()]
            yield app, ws, hello, tmp_path


def test_probe_mode_describes_the_game_and_starts_paused(probing):
    _, _, (session, state), _ = probing
    assert session["mode"] == "probe" and session["trials"] == 2 and session["lanes"] == [{"commands": []}]
    assert session["target"] == {"size": pytest.approx(0.02), "hold": 0.44, "timeout": 5.0}
    assert session["workspace"] == {"low": [-0.06, 0.0], "high": [0.06, 0.12]}
    assert state["paused"] and state["step"] == 0 and not state["done"]


@pytest.mark.parametrize("request_, words", [
    ({"type": "step"}, "real time"),
    ({"type": "speed", "value": 2.0}, "real time"),
    ({"type": "history", "first": 1, "last": 1}, "real time"),
    ({"type": "rewind", "step": 0}, "real time"),
    ({"type": "fault", "id": "delay", "on": True}, "only takes hand moves"),
    ({"type": "source", "name": "recording"}, "only takes hand moves"),
    ({"type": "hand", "move": [2.0, 0.0]}, "hand needs move"),
    ({"type": "reset", "race": {"decoder": "wiener"}}, "one player"),
])
def test_bad_probe_requests_get_an_error(probing, request_, words):
    _, ws, _, _ = probing
    ws.send_json(request_)
    error = ws.receive_json()
    assert error["type"] == "error" and words in error["message"]


def test_a_person_plays_the_probe_game_over_the_server_and_the_session_is_saved(probing):
    _, ws, _, folder = probing
    ws.send_json({"type": "resume"})
    frames = []
    while True:
        message = ws.receive_json()
        if message["type"] == "state":
            if message["done"]:
                break
            continue
        frames.append(message)
        assert message["type"] == "frame" and len(frames) < 1000
        if message["target"] is not None:
            gap = np.array(message["target"]) - np.array(message["cursor"])
            distance = np.hypot(*gap)
            if distance > 1e-4:
                ws.send_json({"type": "hand", "move": list(gap / distance * min(0.2, distance / 0.02) * 0.02)})
    assert frames[-1]["done"] and frames[-1]["saved"] == str(folder / "probe-1.json")
    assert [f["outcome"] for f in frames if f["outcome"]] == ["acquired", "acquired"]
    session = probe.load(folder / "probe-1.json")
    assert [o["acquired"] for o in session["outcomes"]] == [True, True] and session["paused trials"] == []
    ws.send_json({"type": "resume"})
    error = ws.receive_json()
    assert error["type"] == "error" and "probe game is over" in error["message"]
    ws.send_json({"type": "reset", "mode": "probe"})
    session, state = ws.receive_json(), ws.receive_json()
    assert session["mode"] == "probe" and state["step"] == 0 and state["paused"]


def test_leaving_the_page_pauses_the_probe_game_and_marks_the_trial(probing):
    app, ws, _, _ = probing
    ws.send_json({"type": "resume"})
    assert ws.receive_json()["type"] == "state"
    while ws.receive_json()["step"] < 3:
        pass
    ws.close()
    live = app.state.live
    deadline = time.monotonic() + 3.0
    while not live.paused and time.monotonic() < deadline:
        time.sleep(0.01)
    assert live.paused and live.lanes[0].session.paused_trials == {0}


def test_simulate_mode_can_reset_into_the_probe_game_and_back(server):
    _, ws, _ = server
    ws.send_json({"type": "reset", "mode": "probe"})
    session, state = ws.receive_json(), ws.receive_json()
    assert session["mode"] == "probe" and state["paused"]
    ws.send_json({"type": "reset", "mode": "simulate"})
    session, state = ws.receive_json(), ws.receive_json()
    assert session["mode"] == "simulate" and session["grid"]["n"] == 4
