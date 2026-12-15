import sys
import threading

import pytest

from neuromirror.realtime import promote_current_thread


@pytest.mark.skipif(sys.platform != "darwin", reason="time-constraint threads are macOS only")
def test_promotion_works_on_macos_in_a_worker_thread():
    result = []
    worker = threading.Thread(target=lambda: result.append(promote_current_thread(0.01, 0.002, 0.01)))
    worker.start()
    worker.join()
    assert result == [True]


def test_invalid_timing_is_rejected():
    with pytest.raises(ValueError):
        promote_current_thread(0.01, 0.02, 0.01)
    with pytest.raises(ValueError):
        promote_current_thread(0.01, 0.0, 0.01)
