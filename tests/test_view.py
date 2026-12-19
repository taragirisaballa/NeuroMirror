import json
import threading
import time
from urllib.request import urlopen

import numpy as np

from neuromirror import open_recording
from neuromirror.replay import Replay
from neuromirror.view import serve
from test_recording import make_recording


def test_view_serves_the_page_and_every_sample_of_a_replay(tmp_path):
    path, _ = make_recording(tmp_path)
    recording = open_recording(path)
    hub, server = serve("nm-view-test", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert b"NeuroMirror live view" in urlopen(base + "/").read()
        replay = Replay(recording, speed=2.0, name="nm-view-test", events=False, linger=0.5)
        replay.start(wait_for_receiver=15)
        replay.join()
        deadline = time.time() + 5
        while time.time() < deadline:
            snapshot = json.loads(urlopen(base + "/data?after=0").read())
            streams = {s["name"]: s for s in snapshot["streams"]}
            if streams.get("nm-view-test", {}).get("received") == recording.n_samples:
                break
            time.sleep(0.1)
        assert streams["nm-view-test"]["received"] == recording.n_samples
        values = np.hstack([f["values"] for f in snapshot["frames"] if f["stream"] == "nm-view-test"])
        np.testing.assert_array_equal(values, recording.read(0, recording.n_samples))
        later = json.loads(urlopen(base + f"/data?after={snapshot['seq']}").read())
        assert later["frames"] == []
        again = Replay(recording, speed=2.0, name="nm-view-test", events=False, linger=0.5)
        again.start(wait_for_receiver=15)
        again.join()
        deadline = time.time() + 5
        while time.time() < deadline:
            fresh = json.loads(urlopen(base + f"/data?after={snapshot['seq']}").read())
            if sum(len(f["times"]) for f in fresh["frames"] if f["stream"] == "nm-view-test") == recording.n_samples:
                break
            time.sleep(0.1)
        assert sum(len(f["times"]) for f in fresh["frames"] if f["stream"] == "nm-view-test") == recording.n_samples
    finally:
        hub.stop()
        server.shutdown()
        server.server_close()
