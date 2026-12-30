"""The Allen connector, on a small file with the layout of an AllenSDK NWB file."""

import h5py
import numpy as np
import pytest

pytest.importorskip("torch_brain")
from nlb2.bench import Standard, check, prepare
from nlb2.bench.connectors import allen_vcn
from nlb2.bench.session import keep_units

UNITS = 6


@pytest.fixture
def path(tmp_path):
    rng = np.random.default_rng(0)
    text = h5py.string_dtype()
    spikes = [np.sort(rng.uniform(10, 1200, 3000)) for _ in range(UNITS)]
    trial = 30 + np.arange(400) * 0.5
    flash = 250 + np.arange(150) * 2.0
    frame = 600 + np.arange(9000) / 30
    grating = 1000 + np.arange(50) * 3.0
    with h5py.File(tmp_path / "session.nwb", "w") as f:
        f["identifier"], f["general/subject/subject_id"] = "77", "mouse"
        f["units/id"] = np.arange(UNITS) + 900
        f["units/spike_times"] = np.concatenate(spikes)
        f["units/spike_times_index"] = np.cumsum([len(s) for s in spikes])
        f["units/peak_channel_id"] = [30, 10, 20, 40, 10, 30]
        f["units"].create_dataset("quality", data=["good"] * 5 + ["noise"], dtype=text)
        f["units/firing_rate"] = np.full(UNITS, 3000 / 1190)
        for name in ("isi_violations", "amplitude_cutoff", "presence_ratio", "snr"):
            f[f"units/{name}"] = np.ones(UNITS)
        channels = f.create_group("general/extracellular_ephys/electrodes")
        channels["id"], channels["probe_id"] = [10, 20, 30, 40], [1, 1, 2, 2]
        channels.create_dataset("location", data=["VISp", "VISl", "LGd", "CA1"], dtype=text)

        def table(name, start, end, **columns):
            x = f.create_group(f"intervals/{name}_presentations")
            x["id"], x["start_time"], x["stop_time"] = np.arange(len(start)), start, end
            for key, value in columns.items():
                x[key] = value

        table("spontaneous", [0.0], [30.0])
        table("gabors", trial, trial + 0.5, orientation=np.arange(400) % 3 * 45.0, contrast=np.ones(400))
        table("flashes", flash, flash + 0.25, contrast=np.where(np.arange(150) % 2, 0.8, -0.8))
        table("natural_movie_one", frame, frame + 1 / 30 + 1e-4, frame=np.arange(9000.0) % 900)
        table("drifting_gratings", grating, grating + 2, phase=np.arange(50.0), orientation=np.arange(50) % 2 * 90.0)
        bad = f.create_group("intervals/invalid_times")
        bad["start_time"], bad["stop_time"] = [1160.0, 300.0], [1170.0, 310.0]
        bad.create_dataset("tags", data=["EcephysSession", "77", "stimulus", "EcephysProbe", "2", "all"], dtype=text)
        bad["tags_index"] = [3, 6]

        t = np.arange(20, 1190, 0.05)
        run = f.create_group("processing/running/running_speed")
        run["timestamps"], run["data"] = t, np.where(np.arange(len(t)) == 9, 5000, (t + 0.01) / 10)
        f["processing/running/running_speed_end_times/timestamps"] = t + 0.02
        pupil = f.create_group("processing/filtered_gaze_mapping/pupil_area")
        pupil["timestamps"], pupil["data"] = t, np.where(t < 500, np.nan, 0.01)
        pupil["data"].attrs["unit"] = "Pixels ^ 2"
    return tmp_path / "session.nwb", spikes


def test_load(path):
    path, spikes = path
    keep = np.array([True, False, True, True, True, False])
    data = check(allen_vcn.load([path], lambda d: keep))
    assert data.source.session_id == "77"
    assert data.units.id.tolist() == ["900", "902", "903", "904"]
    assert data.units.probe_id.tolist() == ["2", "1", "2", "1"]
    assert data.units.location.tolist() == ["LGd", "VISl", "CA1", "VISp"]
    for row, unit in enumerate(np.flatnonzero(keep)):
        np.testing.assert_array_equal(data.spikes.timestamps[data.spikes.unit_index == row], spikes[unit])

    # Session-wide invalid time leaves the recording. Probe time does not.
    np.testing.assert_allclose(data.recording.end[0], 1160)
    np.testing.assert_allclose(data.recording.start[1], 1170)
    bad = getattr(data.probe_invalid, "2")
    assert (bad.start[0], bad.end[0]) == (300, 310)

    blocks = data.intervals.blocks
    assert blocks.stimulus.tolist() == ["gabors", "flashes", "natural_movie_one", "drifting_gratings"]
    np.testing.assert_allclose(blocks.start, [30, 250, 600, 1000])
    shown = data.intervals.presentations
    count = {s: len(np.unique(shown.condition[shown.stimulus == s])) for s in blocks.stimulus}
    # Contrast is constant in gabors. The grating phase is a frame counter. A movie has one condition per second.
    assert count == {"gabors": 3, "flashes": 2, "natural_movie_one": 30, "drifting_gratings": 2}

    running = data.signals.running_speed
    np.testing.assert_allclose(running.value[running.valid] * 10, running.timestamps[running.valid])
    assert (~running.valid).sum() == 1
    pupil = data.signals.pupil_area
    np.testing.assert_array_equal(pupil.valid, pupil.timestamps >= 500)
    assert dict(zip(data.signal_info.name, data.signal_info.unit))["pupil_area"] == "Pixels ^ 2"  # As in the file.


def test_failed_probe_and_missing_eye_tracking(path):
    path, _ = path
    with h5py.File(path, "a") as f:
        del f["processing/filtered_gaze_mapping"]
    settings = {
        "name": "test", "task": "decoding", "dataset": "allen_vcn",
        "units": {"filters": ["quality == good"], "drop_failed_probes": True},
        "split": {"rule": "blockwise", "by": "blocks"}, "windows": {"within": "blocks"},
        "targets": {
            "running_speed": {"signal": "running_speed"},
            "pupil_area": {"signal": "pupil_area", "required": False},
        },
    }
    standard = Standard.model_validate(settings)
    s = prepare(standard, data=allen_vcn.load([path], lambda d: keep_units(d, standard)))
    assert s.data.units.id.tolist() == ["901", "902", "904"]  # Probe 2 fails in the flash block.
    assert s.missing("pupil_area") and not s.missing("running_speed")
    for name, part in s.splits.items():
        assert not ((part[:, 0] < 1170) & (part[:, 1] > 1160)).any(), name
        assert len(part) >= 4


def test_overlapping_probe_failures_round_trip(path, tmp_path):
    from torch_brain.data import Data

    data = allen_vcn.load([path[0]])
    data.probe_invalid = Data(domain=data.domain, **{
        "1": allen_vcn._merge([(306., 308.), (300., 310.), (309., 311.)]),
        "2": allen_vcn._merge([(305., 320.)]),
    })
    data.save(tmp_path / "77.h5")
    with Data.load(tmp_path / "77.h5") as restored:
        for reset in (False, True):
            part = restored.slice(306., 307., reset_origin=reset)
            for probe, start, end in [("1", 300., 311.), ("2", 305., 320.)]:
                bad = getattr(part.probe_invalid, probe)
                offset = 306. if reset else 0.
                np.testing.assert_array_equal(bad.start, [start - offset])
                np.testing.assert_array_equal(bad.end, [end - offset])


@pytest.mark.parametrize("keep_raw", [False, True])
def test_persistence(path, tmp_path, monkeypatch, keep_raw):
    import hashlib
    from types import SimpleNamespace
    from unittest.mock import Mock

    from nlb2.bench import recordings
    from nlb2.data import S3File, IntegrityError
    from nlb2.data.transfer import _paths

    content = path[0].read_bytes()
    source = S3File("bucket", "file.nwb", len(content), hashlib.md5(content).hexdigest(), "Allen")
    monkeypatch.setattr(recordings, "catalog", lambda name: SimpleNamespace(files=lambda ids: [source]))
    transfer = Mock(side_effect=lambda f, dest, retries: dest.write_bytes(content))
    monkeypatch.setattr("nlb2.data.transfer._transfer", transfer)
    raw, = _paths([source], tmp_path)

    def run(**kwargs):
        return recordings.recording_path("allen_vcn", "77", tmp_path, keep_raw=keep_raw, **kwargs)

    target = run()
    assert raw.exists() == keep_raw
    assert not list(tmp_path.rglob("*.source"))
    assert run() == run(verify_only=True) == target
    transfer.assert_called_once()
    target.write_bytes(b"corrupt")
    with pytest.raises(IntegrityError):
        run(verify_only=True)
    run(repair=True)
    assert run(verify_only=True).is_file()
    assert raw.exists() == keep_raw


def test_failed_conversion_keeps_staged_source(path, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from nlb2.bench import recordings
    from nlb2.data import S3File

    source = S3File("bucket", "file.nwb", 3, "a" * 32, "Allen")
    monkeypatch.setattr(recordings, "catalog", lambda name: SimpleNamespace(files=lambda ids: [source]))
    monkeypatch.setattr(recordings, "download", lambda *a, **kw: [path[0]])
    with pytest.raises(ValueError, match="Expected"):
        recordings.recording_path("allen_vcn", "78", tmp_path)
    assert path[0].is_file()
    assert not list(tmp_path.rglob("78.h5"))
