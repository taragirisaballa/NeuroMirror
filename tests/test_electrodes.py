import h5py
import numpy as np
import pytest

from neuromirror import electrodes
from neuromirror.electrodes import NEURONS, SIZE_GRID, ElectrodeArray, load, lockout, make_neurons, size_over_threshold
from neuromirror.loop_faults import FAULTS, ImplantAge, aged
from neuromirror.simulator import Calibration, Session, Timeline
from test_closed_loop import tuned_encoder

STILL = np.array([0.0, 0.0, 0.0, 0.0, 0.06])


def array(readout="crossings", dead_bins=0.24):
    model = tuned_encoder()
    units = len(model.ceiling)
    channel = np.sort(np.arange(units) % 20) * 2
    is_sorted = np.diff(channel, prepend=-1) == 0
    sizes = np.linspace(1.0, 2.0, units)[:, None] * (1 + SIZE_GRID)
    return ElectrodeArray(model, channel, is_sorted, sizes, dead_bins, readout)


def played(a, steps, seed=0, **state):
    live = a.live(np.random.default_rng(seed), shared=False)
    return np.array([live.step(STILL, **state) for _ in range(steps)])


@pytest.fixture(scope="module")
def calibration():
    return Calibration(array(), seed=0, grid=4, seconds=60, held_out=20, neurons="crossings")


def test_crossings_add_up_the_sources_on_each_electrode():
    a = array()
    assert a.units == 20 and a.read("sorted").units == 40
    rates = a.model.rates(STILL[None])[0]
    expected = np.bincount(a.slot, rates)
    seen = played(a, 20000)
    assert seen.shape == (20000, 20)
    np.testing.assert_allclose(seen.mean(axis=0), expected, rtol=0.05)
    np.testing.assert_allclose(played(a.read("sorted"), 20000).mean(axis=0), rates[a.is_sorted], rtol=0.15)


def test_one_electrode_goes_deaf_after_each_spike_but_its_neighbours_do_not():
    a = array(dead_bins=0.5)
    a.model.weights[-1] = np.log(0.5)
    a.model.weights[:-1] = 0
    seen = played(a, 5000)
    assert seen.max() <= 2
    both = played(a.read("sorted"), 5000)
    partner = np.flatnonzero(np.diff(a.slot[a.is_sorted]) == 0)[0]
    assert (both[:, partner] + both[:, partner + 1]).max() <= 2
    assert np.corrcoef(both[:, partner], both[:, partner + 1])[0, 1] < -0.1
    apart = np.flatnonzero(np.diff(a.slot[a.is_sorted]) != 0)[0]
    assert abs(np.corrcoef(both[:, apart], both[:, apart + 1])[0, 1]) < 0.05


def test_shrinking_spikes_are_lost_smallest_first():
    a = array()
    np.testing.assert_allclose(a.kept(1.0), 1.0)
    kept = a.kept(0.5)
    assert np.all(np.diff(kept) >= 0) and kept[0] == pytest.approx(0.0, abs=0.02) and kept[-1] == 1.0
    sizes = np.linspace(1.0, 2.0, 60)[:, None] * (1 + SIZE_GRID)
    np.testing.assert_allclose(kept, (sizes * 0.5 > 1).mean(axis=1), atol=0.02)
    rates = a.model.rates(STILL[None])[0]
    np.testing.assert_allclose(played(a, 20000, shrink=0.5).mean(axis=0), np.bincount(a.slot, rates * kept), rtol=0.08,
                               atol=0.004)
    louder = np.linspace(0.2, 1.5, 60)
    np.testing.assert_allclose(played(a, 20000, loudness=louder).mean(axis=0), np.bincount(a.slot, louder * rates),
                               rtol=0.06)
    others = np.roll(np.arange(60), 7)
    np.testing.assert_allclose(played(a, 20000, heard=others).mean(axis=0), np.bincount(a.slot, rates[others]), rtol=0.06)


def test_sorting_mistakes_move_spikes_between_neurons_on_one_electrode_only():
    a = array("sorted")
    rates = a.model.rates(STILL[None])[0]
    mixed = np.array([np.mean(rates[a.mates[i]]) for i in range(len(rates))])
    np.testing.assert_allclose(played(a, 30000, mistakes=0.3).mean(axis=0), (0.7 * rates + 0.3 * mixed)[a.is_sorted],
                               rtol=0.15)
    np.testing.assert_array_equal(played(a.read("crossings"), 500, mistakes=0.3), played(a.read("crossings"), 500))


def test_a_mistaken_spike_stays_on_its_own_electrode():
    a = array("sorted")
    a.model.weights[:-1] = 0
    a.model.weights[-1] = np.where(a.channel == 6, 0.0, -30.0)
    seen = played(a, 2000, mistakes=1.0).sum(axis=0)
    here = a.channel[a.is_sorted] == 6
    assert np.all(seen[here] > 100) and seen[~here].sum() == 0


def test_the_age_fault_alone_reaches_the_electrodes(calibration):
    def spikes(**fault):
        session = Session(calibration)
        if fault:
            session.command({"type": "fault", "id": "implant-age", "on": True, **fault})
        return np.array([session.step()["counts"] for _ in range(1500)])

    fresh, same, old = spikes(), spikes(strength=0), spikes(strength=24)
    np.testing.assert_array_equal(fresh, same)
    assert np.abs(np.log((old.mean(axis=0) + 0.01) / (fresh.mean(axis=0) + 0.01))).mean() > 0.3


def test_turning_the_tuning_reaches_every_source_it_should():
    a = array()
    turn = np.linspace(-1, 1, 20)
    np.testing.assert_array_equal(a.live(np.random.default_rng(0)).source_turn(turn), turn[a.slot])
    turned = a.read("sorted").live(np.random.default_rng(0)).source_turn(np.ones(40))
    np.testing.assert_array_equal(turned, a.is_sorted.astype(float))


def test_bad_arrays_are_refused():
    a = array()
    with pytest.raises(ValueError, match="readout"):
        a.read("waveforms")
    with pytest.raises(ValueError, match="order"):
        ElectrodeArray(a.model, a.channel[::-1], a.is_sorted, a.sizes, 0.2)
    with pytest.raises(ValueError, match="neurons"):
        make_neurons("utah")
    with pytest.raises(OSError, match="zenodo.org/records/3854034"):
        make_neurons("crossings", array_path="nowhere.mat")


def test_sessions_play_rewind_and_age_on_an_array(calibration):
    assert calibration.has_array and calibration.n_units == 20
    timeline = Timeline(Session(calibration), every=50)
    frames = []
    for k in range(400):
        if k == 120:
            timeline.command({"type": "fault", "id": "implant-age", "on": True, "strength": 9})
        if k == 180:
            timeline.command({"type": "fault", "id": "tuning-drift", "on": True})
        frames.append(timeline.step())
    assert frames[-1]["fault_levels"]["implant-age"] == {"strength": 9, "since": 120, "level": 1.0}
    assert timeline.frames(150, 400) == frames[150:]
    timeline.rewind(260)
    assert timeline.step() == frames[260]
    state = timeline.session.faults.active["implant-age"][0].array(0)
    assert state["shrink"] == aged(9)["shrink"] < 1 and state["loudness"].shape == state["heard"].shape == (60,)
    shared = {id(x) for x in timeline.session.shared()}
    assert id(calibration.encoder.model) in shared
    assert timeline.session.loop.encoder.array is calibration.encoder


def test_moving_the_age_slider_ages_the_same_electrodes_further(calibration):
    def state(months):
        session = Session(calibration)
        session.command({"type": "fault", "id": "implant-age", "on": True, "strength": months})
        session.step()
        return session.faults.active["implant-age"][0].array(0)

    fresh, young, old = state(0), state(0.2), state(12)
    same = np.arange(60)
    assert fresh["shrink"] == 1 and np.all(fresh["loudness"] == 1) and np.array_equal(fresh["heard"], same)
    moved = lambda s: set(np.flatnonzero(s["heard"] != same))
    assert moved(young) < moved(old) and all(young["heard"][i] == old["heard"][i] for i in moved(young))
    louder = lambda s, months: (np.log(s["loudness"]) + aged(months)["loudness"] ** 2 / 2) / aged(months)["loudness"]
    np.testing.assert_allclose(louder(young, 0.2), louder(old, 12))


def test_an_aged_implant_keeps_its_average_and_replaces_the_share_it_should():
    fault = ImplantAge(20000, np.random.default_rng(0), shrink=0.8, replaced=0.3, loudness=0.5)
    state = fault.array(0)
    assert state["loudness"].mean() == pytest.approx(1, abs=0.02)
    assert np.log(state["loudness"]).std() == pytest.approx(0.5, abs=0.01)
    assert np.mean(state["heard"] != np.arange(20000)) == pytest.approx(0.3, abs=0.01)


def test_array_faults_need_an_array(calibration):
    plain = Session(Calibration(tuned_encoder(), seed=0, grid=4, seconds=20, held_out=5))
    for key in ("implant-age", "sorting-mistakes"):
        assert FAULTS[key].needs_array
        with pytest.raises(ValueError, match="electrode array"):
            plain.command({"type": "fault", "id": key, "on": True})
        Session(calibration).command({"type": "fault", "id": key, "on": True})


def write_recording(path, flip=False):
    rng = np.random.default_rng(3)
    t = 100 + np.arange(5000) / 250
    with h5py.File(path, "w") as f:
        f["t"] = t[None]
        f["cursor_pos"] = np.stack([60 * np.sin(t), 60 + 60 * np.cos(t)])
        spikes = f.create_dataset("spikes", (2, 96), dtype=h5py.ref_dtype)
        shapes = f.create_dataset("wf", (2, 96), dtype=h5py.ref_dtype)
        for c in range(96):
            for slot in range(2):
                name = f"data/{slot}-{c}"
                if slot == 1 and c >= 10 or c == 50:
                    f[name] = np.zeros(2, dtype=np.uint64)
                    f[name].attrs["MATLAB_empty"] = 1
                    f[name + "w"] = np.zeros(2, dtype=np.uint64)
                else:
                    times = np.sort(rng.uniform(100, 119.9, 60 + c))
                    size = 20.0 + 10 * slot + rng.random(len(times))
                    shape = -size[:, None] * np.exp(-0.5 * ((np.arange(48) - 20) / 3) ** 2)
                    f[name] = times[None]
                    f[name + "w"] = shape.T if flip else shape
                spikes[slot, c], shapes[slot, c] = f[name].ref, f[name + "w"].ref


@pytest.mark.parametrize("flip", [False, True])
def test_the_recording_loads_with_its_channels_sizes_and_movement(tmp_path, flip):
    write_recording(tmp_path / "day.mat", flip)
    rec = load(tmp_path / "day.mat")
    assert rec.counts.shape == (999, 105) and rec.is_sorted.sum() == 10
    assert sorted(set(range(96)) - set(rec.channel)) == [50]
    assert rec.counts[:, 0].sum() == len(rec.times[0]) == 60
    assert 20 <= rec.sizes[0].min() and rec.sizes[0].max() <= 21 and 30 <= rec.sizes[1].min()
    np.testing.assert_allclose(rec.position[100], [0.06 * np.sin(102.01), 0.06 + 0.06 * np.cos(102.01)], atol=1e-4)
    np.testing.assert_allclose(rec.velocity[100], [0.06 * np.cos(102.01), -0.06 * np.sin(102.01)], atol=1e-3)
    np.testing.assert_array_equal(rec.crossings()[:, 3], rec.counts[:, rec.channel == 3].sum(axis=1))
    ratio = size_over_threshold(rec)
    assert ratio.shape == (105, 101) and ratio[0, 0] == pytest.approx(1.0, abs=0.01) and ratio[1, 0] > 1.4


def test_the_real_recording_has_the_measured_lockout():
    if not electrodes.PATH.exists():
        pytest.skip("needs the electrode recording")
    rec = load()
    assert rec.counts.shape == (40798, 252) and rec.is_sorted.sum() == 157
    assert 1000 * lockout(rec) == pytest.approx(4.81, abs=0.01)
    assert set(NEURONS) == {"mc-rtt", "mc-rtt memory", "crossings", "sorted"}
