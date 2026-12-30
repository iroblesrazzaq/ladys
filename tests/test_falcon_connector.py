"""The FALCON connector, on small files with the layout of the published NWB files."""

import h5py
import numpy as np
import pytest

pytest.importorskip("torch_brain")
from nlb2.bench import Standard, prepare
from nlb2.bench.connectors import falcon
from nlb2.bench.contract import check

SAMPLES = 3000  # 60 s
FILES = {
    "falcon_m1": ("sub-MonkeyL-held-in-calib", "sub-MonkeyL-held-in-calib_ses-20120924_behavior+ecephys.nwb",
                  "preprocessed_emg", "mV", 0.0),
    "falcon_m2": ("sub-MonkeyN-held-in-calib", "sub-MonkeyN-held-in-calib_ses-2020-10-19-Run1_behavior+ecephys.nwb",
                  "finger_vel", "AU", 0.019),
}
NAMES = {"falcon_m1": ["APL", "ECU"], "falcon_m2": ["index", "mrs"]}


def write(folder, dataset, shift=None):
    directory, name, group, unit, first = FILES[dataset]
    path = folder / directory / name
    path.parent.mkdir(parents=True)
    rng = np.random.default_rng(0)
    times = first + np.arange(SAMPLES) * 0.02
    if shift is not None:
        times[shift:] += 0.01
    scored = np.zeros(SAMPLES, dtype=bool)
    begin = np.arange(0, SAMPLES, 150)  # A trial of 3 s, of which FALCON scores samples 10 to 109.
    for b in begin:
        scored[b + 10:b + 110] = True
    spikes = [rng.permutation(np.r_[times[500], rng.uniform(0, 60, 900)]), np.array([]), rng.uniform(0, 60, 900)]
    value = {n: rng.normal(size=SAMPLES) for n in NAMES[dataset]}
    value[NAMES[dataset][0]][700] = np.nan
    with h5py.File(path, "w") as f:
        for key, data in value.items():
            f[f"acquisition/{group}/{key}/data"], f[f"acquisition/{group}/{key}/timestamps"] = data, times
            f[f"acquisition/{group}/{key}/data"].attrs["unit"] = unit
        f["acquisition/eval_mask/data"], f["acquisition/eval_mask/timestamps"] = scored, times
        f["intervals/trials/start_time"] = first + begin * 0.02 + 0.003
        f["intervals/trials/stop_time"] = first + (begin + 150) * 0.02 - 0.004
        f["units/id"], f["units/electrodes"] = [0, 1, 2], [2, 1, 0]
        f["units/spike_times"], f["units/spike_times_index"] = np.concatenate(spikes), np.cumsum([len(s) for s in spikes])
        f["units/obs_intervals"] = np.tile([0.0, 60.02], (3, 1))
        f.create_dataset("general/extracellular_ephys/electrodes/group_name", data=["a", "b", "c"], dtype=h5py.string_dtype())
    return path, times, spikes, value


def standard(dataset, target):
    return Standard(
        name="falcon", task="decoding", dataset=dataset, targets={"y": dict(signal=target)},
        split=dict(rule="chronological", by="trials", gap_s=2, fractions=dict(train=0.4, val=0.2, test=0.4)),
        windows=dict(within="evaluated", length_s=1.0, bin_ms=20),
    )


@pytest.mark.parametrize("dataset", FILES)
def test_windows_pair_the_counts_and_samples_of_the_falcon_decoders(tmp_path, dataset):
    path, times, spikes, value = write(tmp_path, dataset)
    data = check(falcon.load([path]))
    assert (data.source.dataset, data.source.subject_id) == (dataset, {"falcon_m1": "MonkeyL", "falcon_m2": "MonkeyN"}[dataset])
    assert data.units.id.tolist() == ["0", "2"] and data.units.probe_id.tolist() == ["c", "a"]  # Channel 1 is silent.
    assert (np.diff(data.spikes.timestamps) >= 0).all()

    name = NAMES[dataset][0]
    session = prepare(standard(dataset, name + falcon.FORMATS[dataset][1]), data=data)
    # The official counts: M1 has the 20 ms before each timestamp, and M2 has the 20 ms after it.
    edges = np.r_[times[0] - 0.02, times] if dataset == "falcon_m1" else np.r_[times, times[-1] + 0.02]
    official = np.stack([np.histogram(s, edges)[0] for s in (spikes[0], spikes[2])], -1)
    seen = []
    for part in ("train", "val", "test"):
        target, counts = session.target("y", part), session.counts(session.windows[part][0])
        assert len(target.starts)
        for start, x, y, valid in zip(target.starts, counts, target.values, target.valid):
            first = int(np.argmin(np.abs(edges - start)))
            assert first % 150 >= 10 and first % 150 + 50 <= 110
            np.testing.assert_array_equal(x, official[first:first + 50])
            sample = value[name][first:first + 50]
            np.testing.assert_array_equal(valid, np.isfinite(sample))
            np.testing.assert_allclose(y[valid], sample[valid])
            seen.append(first)
    assert seen == sorted(seen)


def test_a_gap_in_the_timestamps_is_an_error(tmp_path):
    path, *_ = write(tmp_path, "falcon_m2", shift=1000)
    with pytest.raises(ValueError, match="20 ms grid"):
        falcon.load([path])


def test_minival_is_not_used(tmp_path):
    path, *_ = write(tmp_path, "falcon_m1")
    minival = path.with_name(path.name.replace("calib", "minival"))
    assert falcon.load([minival, path]).source.session_id == falcon.load([path]).source.session_id
