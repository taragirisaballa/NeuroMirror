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


def test_quiet_gc_freezes_while_held_and_unfreezes_after_the_last_holder():
    import gc

    from neuromirror.realtime import quiet_gc

    gc.unfreeze()
    with quiet_gc():
        frozen = gc.get_freeze_count()
        assert frozen > 0
        with quiet_gc():
            assert gc.get_freeze_count() >= frozen
        assert gc.get_freeze_count() > 0
    assert gc.get_freeze_count() == 0
