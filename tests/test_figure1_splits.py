from pathlib import Path

import h5py
import numpy as np
import pytest

from nlb2.data._figure1 import figure1_splits, load_figure1, save_figure1_splits
from nlb2.data.recipe import plan


def test_figure1_sessions():
    recipe = Path(__file__).resolve().parents[1] / "configs/download/figure1.yaml"
    files, report = plan(recipe)
    sessions = report["datasets"]["ibl_bwb"]["sessions"]
    assert len(files) == len(sessions) == 29
    assert len({s["subject_id"] for s in sessions.values()}) == 13
    assert all(s["source_group"] == "eval" for s in sessions.values())


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / "session.h5"
    with h5py.File(path, "w") as f:
        f.create_group("subject").attrs["id"] = "mouse"
        f["units/region_cosmos"] = [b"X"] * 5
        f["units/location"] = np.zeros((5, 3))
        f["spikes/timestamps"] = [0.0, 0.005, 0.02, 0.999, 1.0]
        f["spikes/unit_index"] = [4, 4, 0, 1, 4]
        f.create_group("brainset").attrs["unit_filtering"] = "selected_units"
        f["units/id"] = [b"a", b"b", b"c", b"d", b"e"]
        f["units/region_beryl"] = [b"A", b"A", b"B", b"B", b"C"]
        w = f.create_group("task_aligned_intervals/movement_window")
        starts = np.arange(66) * 2.0
        starts[1] = 0.5  # Overlaps the first window.
        w["start"], w["end"], w["trial_index"] = starts, starts + 1, np.arange(66)
        f["wheel/domain/start"] = [0.0]
        f["wheel"].attrs["sampling_rate"] = 50
        f["wheel/wheel_speed"] = np.zeros(132 * 50)
        f["wheel/wheel_speed"][200:250] = np.nan  # Invalid third window.
        for i, name in enumerate(("train", "val", "test")):
            f[f"ts1_{name}_domain/start"] = [44 * i]
            f[f"ts1_{name}_domain/end"] = [44 * (i + 1)]

    return path


def test_figure1_windows_and_mask(recording):
    with h5py.File(recording, "r+") as f:
        splits, mask = figure1_splits(f)
        np.testing.assert_array_equal(splits["train"], [0, *range(3, 22)])
        np.testing.assert_array_equal(splits["val"], np.arange(22, 44))
        np.testing.assert_array_equal(splits["test"], np.arange(44, 66))
        assert mask[:2].sum() == mask[2:4].sum() == 1
        assert not mask[4]
        f["task_aligned_intervals/movement_window/trial_index"][22] = 0
        with pytest.raises(ValueError, match="Overlapping"):
            figure1_splits(f)


def test_load_from_saved_splits(recording, tmp_path):
    path = tmp_path / "splits.npz"
    save_figure1_splits(recording, path)
    with np.load(path) as saved:
        assert set(saved.files) == {"eid", "heldout", "train", "val", "test"}
    data = load_figure1(recording, path)
    train = data["splits"]["train"]
    assert train["counts"].shape == (20, 50, 5)
    assert train["counts"][0, 0, 4] == 2
    assert train["counts"][0, 1, 0] == train["counts"][0, 49, 1] == 1
    assert train["counts"].sum() == 4  # The spike at exactly one second is excluded.
    assert train["spike_units"][0].tolist() == [2, 2, 0]  # Only held-in events.
    assert np.isfinite(train["behavior"]).all()
    other = recording.rename(tmp_path / "other.h5")
    with pytest.raises(ValueError, match="another recording"):
        load_figure1(other, path)
