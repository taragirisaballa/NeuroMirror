import threading

import numpy as np
import pytest

from neuromirror import open_recording
from neuromirror.cli import describe, main, monitor
from neuromirror.replay import Replay
from test_recording import make_recording


def test_info_lists_the_recording_and_its_issues(tmp_path, capsys):
    path, _ = make_recording(tmp_path)
    assert main(["info", str(path)]) == 0
    out = capsys.readouterr().out
    assert "2 eeg channels, 100 Hz, 2.0 s" in out
    assert "reference is not documented" in out


def test_info_reads_nwb_sessions(tmp_path):
    pytest.importorskip("pynwb")
    from test_session import write_nwb

    lines = describe(write_nwb(tmp_path / "s.nwb", spikes=[np.array([0.1, 0.2]), np.array([0.3])]))
    assert any("spikes: 2 units, 3 spikes, tick 100 ms" in line for line in lines)
    assert any(line.startswith("  signal ") for line in lines)


def test_bad_files_give_a_message_and_exit_code(tmp_path, capsys):
    assert main(["info", str(tmp_path / "nothing.edf")]) == 1
    assert "file not found" in capsys.readouterr().err


def test_monitor_counts_every_sample_of_a_replay(tmp_path):
    path, _ = make_recording(tmp_path)
    recording = open_recording(path)
    lines = []
    result = {}
    watcher = threading.Thread(target=lambda: result.update(r=monitor("nm-cli-test", idle=1.0, out=lines.append)))
    watcher.start()
    Replay(recording, speed=2.0, name="nm-cli-test", events=False, linger=0.5).run(wait_for_receiver=15)
    watcher.join()
    assert result["r"]["nm-cli-test"] == {"rows": recording.n_samples, "gaps": 0}
    assert lines[0] == "watching nm-cli-test (EEG)"


@pytest.mark.parametrize("level,noisy", [(None, False), ("0", True)])
def test_liblsl_logs_are_quiet_unless_asked_for(level, noisy, tmp_path):
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k not in ("LSLAPICFG", "NEUROMIRROR_LSL_LOG")}
    if level is not None:
        env["NEUROMIRROR_LSL_LOG"] = level
    code = "import neuromirror; from mne_lsl.lsl import StreamInfo; StreamInfo('x', 'EEG', 1, 10.0, 'float64', 'y')"
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert out.returncode == 0
    assert ("INFO|" in out.stderr + out.stdout) == noisy


def test_simulate_refuses_bad_neuron_choices_before_fitting_anything(tmp_path, capsys):
    data = tmp_path / "mc_rtt.nwb"
    data.touch()
    start = ["simulate", "--data", str(data)]
    for extra, message in ((["--neurons", "crossings", "--replay"], "leave out --replay"),
                           (["--neurons", "sorted", "--probe"], "leave out --replay and --probe"),
                           (["--neurons", "crossings", "--array", str(tmp_path / "gone.mat")], "gone.mat not found")):
        assert main(start + extra) != 0
        assert message in capsys.readouterr().err
