import numpy as np
import pytest
from scipy.optimize import minimize

from neuromirror.asr import ASR, geometric_median

RATE = 160.0


def eeg(seconds=60, channels=8, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    sources = rng.normal(0, 1, (channels, n))
    sources[0] += 2 * np.sin(2 * np.pi * 10 * t)
    return 1e-5 * rng.normal(0, 1, (channels, channels)) @ sources


def with_blink(data, onset=30.0, length=0.4, size=5e-3):
    out = data.copy()
    first, n = int(onset * RATE), int(length * RATE)
    pattern = np.zeros(data.shape[0])
    pattern[:3] = [1.0, 0.8, 0.5]
    out[:, first : first + n] += size * pattern[:, None] * np.sin(np.pi * np.arange(n) / n) ** 2
    return out, slice(first, first + n)


def test_geometric_median_matches_direct_minimization_and_ignores_outliers():
    points = np.random.default_rng(1).normal(0, 1, (30, 3))
    points[0] = [500, 500, 500]
    found = geometric_median(points)
    best = minimize(lambda y: np.linalg.norm(points - y, axis=1).sum(), points[1:].mean(0)).x
    np.testing.assert_allclose(found, best, atol=1e-4)
    assert np.linalg.norm(found) < 1.0


def test_clean_data_passes_through_unchanged():
    data = eeg()
    asr = ASR(RATE).calibrate(eeg(seed=1))
    out = asr.process(data)
    assert sum(asr.removed) == 0
    np.testing.assert_array_equal(out, data)


def test_large_artifact_is_removed_and_the_rest_is_untouched():
    clean = eeg()
    dirty, blink = with_blink(clean)
    asr = ASR(RATE).calibrate(eeg(seed=1))
    out = asr.process(dirty)
    before = np.sum((dirty[:, blink] - clean[:, blink]) ** 2)
    after = np.sum((out[:, blink] - clean[:, blink]) ** 2)
    assert after < 0.15 * before
    settled = slice(blink.start + 32, blink.stop)
    assert np.sum((out[:, settled] - clean[:, settled]) ** 2) < 1e-3 * np.sum((dirty[:, settled] - clean[:, settled]) ** 2)
    assert max(asr.removed) >= 1
    np.testing.assert_array_equal(out[:, : blink.start - 16], clean[:, : blink.start - 16])
    np.testing.assert_array_equal(out[:, -1000:], clean[:, -1000:])


@pytest.mark.parametrize("size", [1, 7, 16, 33, 1000])
def test_output_does_not_depend_on_chunking(size):
    dirty, _ = with_blink(eeg())
    whole = ASR(RATE).calibrate(eeg(seed=1)).process(dirty)
    asr = ASR(RATE).calibrate(eeg(seed=1))
    chunked = np.concatenate(
        [asr.process(dirty[:, i : i + size]) for i in range(0, dirty.shape[1], size)], axis=1
    )
    np.testing.assert_array_equal(chunked, whole)


def test_output_never_depends_on_future_samples():
    dirty, blink = with_blink(eeg())
    changed = dirty.copy()
    changed[:, blink.stop :] *= 50
    first = ASR(RATE).calibrate(eeg(seed=1)).process(dirty)
    second = ASR(RATE).calibrate(eeg(seed=1)).process(changed)
    np.testing.assert_array_equal(first[:, : blink.stop], second[:, : blink.stop])


def test_misuse_is_refused():
    with pytest.raises(RuntimeError):
        ASR(RATE).reset()
    with pytest.raises(ValueError):
        ASR(RATE).calibrate(eeg(seconds=0.5))


def run_with_lookahead(data, size=None):
    asr = ASR(RATE, lookahead=0.3).calibrate(eeg(seed=1))
    if size is None:
        return np.concatenate([asr.process(data), asr.flush()], axis=1), asr
    pieces = [asr.process(data[:, i : i + size]) for i in range(0, data.shape[1], size)]
    return np.concatenate(pieces + [asr.flush()], axis=1), asr


def test_lookahead_catches_the_onset_at_the_cost_of_delay():
    clean = eeg()
    dirty, blink = with_blink(clean)
    out, asr = run_with_lookahead(dirty)
    assert asr.delay == 48 and out.shape == dirty.shape
    before = np.sum((dirty[:, blink] - clean[:, blink]) ** 2)
    assert np.sum((out[:, blink] - clean[:, blink]) ** 2) < 0.02 * before
    np.testing.assert_array_equal(out[:, -1000:], clean[:, -1000:])


@pytest.mark.parametrize("size", [1, 7, 16, 1000])
def test_lookahead_output_does_not_depend_on_chunking(size):
    dirty, _ = with_blink(eeg())
    np.testing.assert_array_equal(run_with_lookahead(dirty, size)[0], run_with_lookahead(dirty)[0])


def test_lookahead_releases_samples_exactly_delay_late():
    asr = ASR(RATE, lookahead=0.3).calibrate(eeg(seed=1))
    released = sum(asr.process(c).shape[1] for c in np.array_split(eeg(seconds=5), 37, axis=1))
    assert released == (800 // 16) * 16 - asr.delay


def test_apply_cleans_a_whole_run_and_can_be_reused():
    dirty, _ = with_blink(eeg())
    asr = ASR(RATE, lookahead=0.1).calibrate(eeg(seed=1))
    first = asr.apply(dirty)
    np.testing.assert_array_equal(asr.apply(dirty), first)
    assert first.shape == dirty.shape


def test_agrees_with_meegkit_on_a_large_burst():
    reference = pytest.importorskip("meegkit.asr")
    clean = eeg()
    dirty, blink = with_blink(clean)
    before = np.sum((dirty[:, blink] - clean[:, blink]) ** 2)
    ours, _ = run_with_lookahead(dirty)
    theirs = reference.ASR(sfreq=RATE, cutoff=20)
    theirs.fit(eeg(seed=1))
    for out in (ours, theirs.transform(dirty)):
        assert np.sum((out[:, blink] - clean[:, blink]) ** 2) < 0.01 * before
