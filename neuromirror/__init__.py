import os
from pathlib import Path

from .recording import Channel, Event, Recording, RecordingError, open_recording

__all__ = ["Channel", "Event", "Recording", "RecordingError", "open_recording"]

LSL_CONFIGS = [Path("lsl_api.cfg"), Path.home() / "lsl_api" / "lsl_api.cfg", Path("/etc/lsl_api/lsl_api.cfg")]


def _quiet_lsl():
    if os.environ.get("LSLAPICFG") or any(path.is_file() for path in LSL_CONFIGS):
        return
    try:
        level = int(os.environ.get("NEUROMIRROR_LSL_LOG", "-3"))
        from mne_lsl.lsl import set_config_content

        set_config_content(f"[log]\nlevel = {level}\n")
    except (ImportError, NotImplementedError, ValueError):
        pass


_quiet_lsl()
