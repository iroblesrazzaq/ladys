"""The NLB connector, on small files with the layout of the published NWB files."""

import hashlib

import h5py
import numpy as np
import pytest

pytest.importorskip("torch_brain")
from nlb2.bench import BenchmarkDataModule, ContractError, Standard, connectors, prepare
from nlb2.bench.connectors import nlb
from nlb2.bench.contract import check
from nlb2.bench.session import keep_units
from nlb2.bench.standard import Target

BINS = 140
STANDARD = dict(
    name="nlb", task="co_smoothing", dataset="nlb", heldout_field="heldout",
    split=dict(rule="published", by="windows", gap_s=0), windows=dict(within="windows", length_s=0.7, bin_ms=5),
)


def write(path, ids, spikes, trials, observed, **units):
    text = h5py.string_dtype()
    with h5py.File(path, "w") as f:
        f["general/subject/subject_id"] = "Jenkins"
        f["units/id"], f["units/electrodes"] = ids, np.array(ids) % 1000 // 10 - 1
        f["units/spike_times"] = np.concatenate(spikes)
        f["units/spike_times_index"] = np.cumsum([len(s) for s in spikes])
        f["units/obs_intervals"] = np.tile(observed, (len(ids), 1))
        for key, value in units.items():
            f[f"units/{key}"] = value
        f.create_dataset("general/extracellular_ephys/electrodes/group_name", data=["PMd"] * 96 + ["M1"] * 96, dtype=text)
        for key, value in zip(("start_time", "stop_time", "move_onset_time"), trials):
            f[f"intervals/trials/{key}"] = value
        f.create_dataset("intervals/trials/split", data=trials[3], dtype=text)


@pytest.fixture
def files(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    folder = tmp_path / "000140" / "sub-Jenkins"
    folder.mkdir(parents=True)
    train, test = (folder / f"sub-Jenkins_ses-small_desc-{k}.nwb" for k in ("train_behavior+ecephys", "test_ecephys"))
    start = np.arange(8) * 2.0
    onset = start + 0.5031  # Not on the 5 ms grid. The window then starts at the next edge.
    onset[2] = np.nan
    spikes = [np.sort(np.r_[2.255, rng.uniform(0, 16, 300)]) for _ in range(4)]
    write(train, [1011, 1012, 2011, 2022], spikes, (start, start + 2, onset, ["train", "val", "none"] + ["train"] * 5), [[0, 16]],
          heldout=[False, True, False, True])
    clock = np.arange(16000) / 1000
    clock = clock[(clock < 5) | (clock >= 5.4)]  # The published maze files have gaps like this one.
    with h5py.File(train, "a") as f:
        group = f.create_group("processing/behavior/hand_vel")
        group["timestamps"], group["data"] = clock, np.c_[100 * np.sin(clock), 100 * np.cos(clock)]
        group["data"].attrs["conversion"] = 0.001
    start = np.arange(3) * 0.8
    write(test, [1011, 2011], [np.sort(rng.uniform(0, 2.3, 60)) for _ in range(2)], (start, start + 0.7, start + 0.25, ["test"] * 3),
          np.c_[start, start + 0.7])
    counts = rng.poisson(0.1, (3, BINS, 2))
    with h5py.File(tmp_path / "eval_data_test.h5", "w") as f:
        f["mc_maze_small/eval_spikes_heldout"] = counts.astype("f2")
        f["mc_maze_small/eval_behavior"] = np.arange(3 * BINS * 2.0).reshape(3, BINS, 2)
    digest = hashlib.sha256((tmp_path / "eval_data_test.h5").read_bytes()).hexdigest()
    monkeypatch.setattr(nlb, "TARGETS_SHA256", digest)
    return [train, test], spikes, counts


def test_published_split_mask_and_counts(files):
    paths, spikes, counts = files
    data = check(nlb.load(paths))
    session = prepare(Standard(**STANDARD), data=data)
    assert session.heldout.tolist() == [False, True, False, True]
    assert data.units.probe_id.tolist() == ["PMd", "PMd", "M1", "M1"]
    assert len(data.recording) == 1 + 3  # The test file has a pause after each trial.
    assert {k: len(starts) for k, (starts, _) in session.windows.items()} == {"train": 6, "val": 1, "test": 3}
    assert all(scored.all() for _, scored in session.windows.values())

    # Validation window of the trial that starts at 2 s: onset 2.5031 - 0.25, then the next edge.
    edges = 2.255 + np.arange(BINS + 1) * 0.005
    expected = np.stack([np.histogram(s, edges)[0] for s in spikes], axis=1)
    found = session.counts(session.windows["val"][0])[0]
    np.testing.assert_array_equal(found, expected)
    assert found[0].min() >= 1  # The spike at 2.255 s is on the edge and belongs to this bin.

    # The published counts of the held-out units come back without a change.
    np.testing.assert_array_equal(session.counts(session.windows["test"][0])[..., session.heldout], counts)


def test_heldout_test_counts_stay_counts(files, monkeypatch):
    paths, _, counts = files
    data = check(nlb.load(paths))
    session = prepare(Standard(**STANDARD), data=data)
    starts = session.windows["test"][0]

    # No spike times are invented for the held-out units.
    hidden = data.spikes.timestamps[session.heldout[data.spikes.unit_index]]
    assert not (hidden >= starts[0]).any()

    # The counts belong to one grid of windows and bins. Another grid would need spike times.
    for wrong in (starts + 0.005, starts - 0.1):
        with pytest.raises(ValueError, match="published windows"):
            session.counts(wrong)
    with pytest.raises(ValueError, match="published windows"):
        coarse = Standard(**{**STANDARD, "windows": dict(within="windows", length_s=0.7, bin_ms=10)})
        prepare(coarse, data=data).counts(starts)

    # These units cannot be an input.
    data.units.heldout = np.array([True, False, False, False])
    with pytest.raises(ValueError, match="Hold them out"):
        prepare(Standard(**STANDARD), data=data)

    # The training loader gives the same counts.
    monkeypatch.setattr(connectors, "_download", lambda *args: paths)
    module = BenchmarkDataModule(Standard(**STANDARD), "mc_maze_small", batch_size=2)
    module.setup()
    found = np.concatenate([batch["heldout_spikes"] for batch in module.test_loader()])
    np.testing.assert_array_equal(found, counts)


def test_velocity_targets_use_the_lag_and_the_published_test_values(files):
    settings = {k: v for k, v in STANDARD.items() if k != "heldout_field"} | dict(
        task="decoding", units=dict(filters=["heldout == False"]),
        targets={k: dict(signal=k, lag_s=0.12) for k in ("hand_vel_x", "hand_vel_y")},
    )
    standard = Standard(**settings)
    keep = lambda data: keep_units(data, standard)  # noqa: E731
    data = check(nlb.load(files[0], keep))
    assert data.units.id.tolist() == ["1011", "2011"]  # The others have no spike times in the test trials.
    assert data.signal_info.unit.tolist() == ["mm/s", "mm/s"]
    session = prepare(standard, data=data)
    x, y = (session.target(name, "val") for name in standard.targets)
    time = 2.255 + 0.12 + np.arange(BINS) * 0.005
    np.testing.assert_allclose(x.values[0], 100 * np.sin(time), atol=0.05)
    np.testing.assert_allclose(y.values[0], 100 * np.cos(time), atol=0.05)
    assert x.valid.all()

    # Samples in the gap of the source stay invalid.
    assert not data.signals.hand_vel_x.valid[1000:1080].any()

    with h5py.File(files[0][0].parents[2] / "eval_data_test.h5") as f:
        published = f["mc_maze_small/eval_behavior"][:]
    found = np.stack([session.target(name, "test").values for name in standard.targets], axis=2)
    np.testing.assert_array_equal(found, published)


def test_boolean_unit_filters_and_lag_are_checked(files):
    data = nlb.load(files[0])
    held = Standard(**{**STANDARD, "units": dict(filters=["heldout == True"])})
    assert keep_units(data, held).tolist() == [False, True, False, True]
    for text in ("heldout == false", "heldout > 0"):
        with pytest.raises(ValueError, match="is a boolean"):
            keep_units(data, Standard(**{**STANDARD, "units": dict(filters=[text])}))
    with pytest.raises(ValueError, match="lag_s needs a signal"):
        Target(label="trials.choice", align="trials.start", lag_s=0.1)


def test_contract_checks_binned_counts(files):
    def broken(change):
        data = nlb.load(files[0])
        change(data)
        with pytest.raises(ContractError) as error:
            check(data)
        return str(error.value)

    def late_window(data):  # Move one window over training time, where these units have spike times.
        w = data.binned.windows
        w.start[0], w.end[0] = 2.0, 2.7

    def negative(data):
        data.binned.windows.counts = data.binned.windows.counts.astype(int) - 1

    assert "both spike times and binned counts" in broken(late_window)
    assert "not negative" in broken(negative)
    assert "fill each window" in broken(lambda data: setattr(data.binned, "bin_s", 0.01))


def test_wrong_targets_and_settings(files, monkeypatch):
    monkeypatch.setattr(nlb, "TARGETS_SHA256", "0")
    with pytest.raises(ValueError, match="checksum"):
        nlb.load(files[0])
    published = {"rule": "published", "by": "windows"}
    assert Standard(**{**STANDARD, "split": published}).split.gap_s == 0
    with pytest.raises(ValueError, match="gap_s"):
        Standard(**{**STANDARD, "split": {**published, "gap_s": 20}})
    with pytest.raises(ValueError, match="only for co_smoothing"):
        Standard(**{**STANDARD, "heldout_fraction": 0.2})


def test_only_a_rounding_overlap_is_closed():
    start = np.array([0.0, 0.6, 1.2])
    end = np.array([0.6 + 1e-13, 1.3, 1.8])
    assert nlb._close(start, end).tolist() == [0.6, 1.3, 1.8]


def test_a_bad_download_does_not_stay(files, tmp_path, monkeypatch):
    target = tmp_path / "eval_data_test.h5"
    good = target.read_bytes()
    target.unlink()
    for body, ok in ((b"<html>", False), (good, True)):
        monkeypatch.setattr(nlb, "urlretrieve", lambda url, path, body=body: path.write_bytes(body))
        if ok:
            assert nlb._targets(tmp_path) == target
        else:
            with pytest.raises(ValueError, match="checksum"):
                nlb._targets(tmp_path)
            assert not list(tmp_path.glob("eval_data*"))


def test_lfads_scores_the_published_counts(files, monkeypatch, tmp_path):
    from nlb2 import Experiment, load_experiment_config
    from nlb2.bench import connectors, lock

    paths, _, counts = files
    monkeypatch.setattr(connectors, "_download", lambda *args: paths)
    monkeypatch.setattr(lock, "read", lambda standard: None)  # Synthetic files cannot match the shipped lock.
    config = load_experiment_config("configs/experiment/real/nlb/lfads/maze.yaml")
    config.output_dir = str(tmp_path)
    config.trainer.epochs = 1
    result = Experiment(config).run()
    with np.load(result.run_dir / "test_predictions.npz") as saved:
        np.testing.assert_array_equal(saved["target_spikes"], counts)
        assert saved["target_score_mask"].all()
        assert saved["pred_counts"].shape == counts.shape
