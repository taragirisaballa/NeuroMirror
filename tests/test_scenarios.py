import numpy as np
import pytest

from neuromirror.scenarios import (
    BadChannels,
    Blinks,
    Drift,
    LineNoise,
    Muscle,
    keyed_noise,
)

RATE = 160.0
CHANNELS = ["Fp1", "Fpz", "Fp2", "Fz", "C3", "Cz", "C4", "T7", "T8", "Oz"]
N = 160 * 120


def build(kind, seed=0):
    options = {"names": ["C3"], "mode": "noisy", "onset": 10.0} if kind is BadChannels else {}
    return kind(RATE, CHANNELS, N, seed=seed, **options)


def clean():
    return np.random.default_rng(9).normal(0, 1e-5, (len(CHANNELS), N))


@pytest.mark.parametrize("kind", [Blinks, Muscle, LineNoise, Drift, BadChannels])
@pytest.mark.parametrize("size", [1, 10, 97, 1000])
def test_scenarios_do_not_depend_on_chunking(kind, size):
    scenario, data = build(kind), clean()
    whole = scenario.transform(data, 0)
    chunked = np.concatenate(
        [scenario.transform(data[:, i : i + size], i) for i in range(0, N, size)], axis=1
    )
    np.testing.assert_array_equal(chunked, whole)
    assert not np.array_equal(whole, data)


@pytest.mark.parametrize("kind", [Blinks, Muscle, LineNoise, Drift, BadChannels])
def test_scenarios_are_reproducible_from_the_seed(kind):
    data = clean()
    np.testing.assert_array_equal(build(kind).transform(data, 0), build(kind).transform(data, 0))
    assert not np.array_equal(build(kind).transform(data, 0), build(kind, 1).transform(data, 0))


def test_transform_does_not_modify_its_input():
    data = clean()
    before = data.copy()
    build(Blinks).transform(data, 0)
    np.testing.assert_array_equal(data, before)


def test_keyed_noise_is_the_same_however_it_is_sliced():
    whole = keyed_noise(3, 7, 0, 1000, 2)
    np.testing.assert_array_equal(keyed_noise(3, 7, 255, 513, 2), whole[:, 255:513])


def test_blinks_are_frontal_and_logged():
    scenario = build(Blinks)
    added = scenario.transform(np.zeros((len(CHANNELS), N)), 0)
    assert 15 <= len(scenario.events) <= 50
    peak = np.abs(added).max(axis=1)
    fpz, cz, oz = CHANNELS.index("Fpz"), CHANNELS.index("Cz"), CHANNELS.index("Oz")
    assert 100e-6 < peak[fpz] <= 1.3 * 150e-6
    assert peak[cz] < 0.15 * peak[fpz] and peak[oz] < 0.02 * peak[fpz]
    for event in scenario.events:
        first = round(event["onset"] * RATE)
        assert np.abs(added[fpz, first : first + round(event["duration"] * RATE)]).max() > 0


def test_muscle_is_temporal_and_in_band():
    added = build(Muscle).transform(np.zeros((len(CHANNELS), N)), 0)
    t7 = added[CHANNELS.index("T7")]
    assert np.all(added[CHANNELS.index("Cz")] == 0) and t7.std() > 0
    spectrum = np.abs(np.fft.rfft(t7)) ** 2
    freqs = np.fft.rfftfreq(N, 1 / RATE)
    assert spectrum[(freqs >= 20) & (freqs <= 60)].sum() > 0.95 * spectrum.sum()


def test_line_noise_sits_at_its_frequency():
    added = build(LineNoise).transform(np.zeros((len(CHANNELS), N)), 0)
    freqs = np.fft.rfftfreq(N, 1 / RATE)
    assert freqs[np.argmax(np.abs(np.fft.rfft(added[0])))] == pytest.approx(60.0)


def test_drift_is_slow():
    added = build(Drift).transform(np.zeros((len(CHANNELS), N)), 0)
    spectrum = np.abs(np.fft.rfft(added[0] * np.hanning(N))) ** 2
    freqs = np.fft.rfftfreq(N, 1 / RATE)
    assert spectrum[freqs <= 0.55].sum() > 0.99 * spectrum.sum()


def test_bad_channels_start_at_their_onset():
    data = clean()
    flat = BadChannels(RATE, CHANNELS, N, ["C3", "Cz"], "flat", onset=10.0).transform(data, 0)
    rows = [CHANNELS.index("C3"), CHANNELS.index("Cz")]
    assert np.all(flat[rows, 1600:] == 0)
    np.testing.assert_array_equal(flat[rows, :1600], data[rows, :1600])
    with pytest.raises(ValueError):
        BadChannels(RATE, CHANNELS, N, ["Xx"])
