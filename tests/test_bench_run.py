"""The evaluation rules and the saved record, on synthetic data."""

import json

import numpy as np
import pytest

pytest.importorskip("torch_brain")
from filelock import Timeout
from torch_brain.data import Interval

from nlb2.bench import Standard, connectors, prepare
from nlb2.bench import run as run_module
from nlb2.bench.baselines import stimulus
from nlb2.bench.evaluate import Rates, evaluate

from .test_bench import recording, standard

CO_SMOOTHING = {"task": "co_smoothing", "targets": {}, "heldout_fraction": 0.2}


def test_encoders_never_see_heldout_units():
    data = recording()
    s = prepare(standard(**CO_SMOOTHING), data=data)
    assert s.heldout.sum() == 4
    full = {len(starts): s.counts(starts)[..., ~s.heldout] for starts, _ in s.windows.values()}

    def encode(counts, starts):
        np.testing.assert_array_equal(counts, full[len(starts)])
        return counts

    score = evaluate(s, {"raw": encode})["heldout_units"]
    assert score["metric"] == "bits_per_spike" and set(score["also"]) == {"poisson_d2"}
    assert score["samples"] == {k: int(mask.sum()) for k, (_, mask) in s.windows.items()}
    assert score["test"] < 0.01  # The spikes are random.


class LinearModel:
    """Learns all units from the held-in units with least squares."""

    def __init__(self, scale=1.0):
        self.scale, self.fits, self.seen = scale, 0, []

    def fit(self, counts, starts, heldout):
        self.fits += 1
        self.trained_on = counts
        x = counts[..., ~heldout].reshape(-1, (~heldout).sum())
        self.weights = np.linalg.lstsq(x, counts.reshape(len(x), -1), rcond=None)[0]

    def __call__(self, counts, starts):
        self.seen.append(counts.shape[-1])
        return Rates(self.scale * counts @ self.weights)


def copied_units():
    """A session in which each held-out unit fires together with one held-in unit."""
    s = prepare(standard(**CO_SMOOTHING), data=recording())
    source = np.arange(len(s.heldout))
    source[s.heldout] = np.flatnonzero(~s.heldout)[: s.heldout.sum()]
    counts = type(s).counts
    object.__setattr__(s, "counts", lambda starts: counts(s, starts)[..., source])
    return s


def test_a_model_trains_on_all_units_and_then_infers_the_heldout_units():
    s, model = copied_units(), LinearModel()
    score = evaluate(s, {"linear": model})["heldout_units"]
    np.testing.assert_array_equal(model.trained_on, s.counts(s.windows["train"][0]))
    assert model.fits == 1 and set(model.seen) == {(~s.heldout).sum()}
    assert score["penalty"] is None and score["test"] > 0.5


def test_own_rates_are_scored_without_a_readout():
    s = copied_units()
    good = evaluate(s, {"": LinearModel()})["heldout_units"]
    wrong_scale = evaluate(s, {"": LinearModel(3.0)})["heldout_units"]  # A fitted readout would repair this.
    assert wrong_scale["test"] < good["test"] - 0.5
    with pytest.raises(ValueError, match="all 20 units"):
        evaluate(s, {"": lambda counts, starts: Rates(counts)})


def test_behavior_is_decoded_from_own_rates():
    s = prepare(standard(targets={"regular": {"signal": "regular", "metric": "r2"}}), data=recording())
    model = LinearModel()
    own = evaluate(s, {"": model})["regular"]
    same = evaluate(s, {"": lambda counts, starts: counts @ model.weights})["regular"]
    assert own == same and model.fits == 1 and set(model.seen) == {len(s.heldout)}


def test_the_choice_uses_validation_and_never_test():
    s = prepare(standard(targets={"regular": {"signal": "regular", "metric": "r2"}}), data=recording())
    x = {k: s.target("regular", k) for k in s.windows}
    noise = np.random.default_rng(0)

    def oracle(*good):
        """Features that hold the target in the given splits, and noise in the others."""
        def encode(counts, starts):
            split = next(k for k in x if np.array_equal(x[k].starts, starts))
            value = x[split].values[..., None]
            return value if split in good else noise.normal(size=value.shape) * 100
        return encode

    encoders = {"test": oracle("train", "test"), "val": oracle("train", "val")}
    score = evaluate(s, encoders)["regular"]
    assert score["setting"] == "val" and score["val"] > 0.9 and score["test"] < 0


def test_stimulus_features_name_the_condition_on_the_screen():
    data = recording()
    start = np.arange(0.0, 1990, 0.5)
    data.intervals.presentations = Interval(
        start, start + 0.25, valid=np.arange(len(start)) % 5 != 0,
        stimulus=np.array(["a", "b"])[np.arange(len(start)) % 2], condition=(np.arange(len(start)) % 4).astype(str),
    )
    s = prepare(standard(), data=data)
    starts = s.windows["train"][0]
    x = stimulus(s)["lag=60ms"](None, starts)
    t = starts[:, None] + (np.arange(x.shape[1]) + 0.5) * s.standard.windows.dt - 0.06
    i = np.floor(t / 0.5).astype(int)
    on = (t - i * 0.5 < 0.25) & (i % 5 != 0)
    assert x.shape[2] == 2 + 4
    np.testing.assert_array_equal(x.sum(2), 2 * on)
    np.testing.assert_array_equal(x[..., :2].argmax(2)[on], i[on] % 2)
    np.testing.assert_array_equal(x[..., 2:].argmax(2)[on], np.array([0, 2, 1, 3])[i[on] % 4])  # a/0 a/2 b/1 b/3


def test_run_saves_a_record_and_continues(tmp_path, monkeypatch):
    loaded = []

    def fake(standard, sid, cache=None):
        loaded.append(sid)
        if sid == broken:
            raise OSError("download failed")
        data = recording()
        data.source.session_id = sid
        return prepare(standard, data=data)

    class Table(dict):
        def __missing__(self, key):
            return type("Row", (), {"files": ()})

    monkeypatch.setattr(run_module, "prepare", fake)
    monkeypatch.setattr(run_module, "catalog", lambda name: type("C", (), {"sessions": Table()}))
    monkeypatch.setattr(Standard, "session_ids", lambda self: ["a", "b", "c"])
    s, broken = standard(**CO_SMOOTHING), "b"
    with pytest.raises(OSError):
        run_module.run(s, "smoothing", tmp_path / "x")
    assert (tmp_path / "x/a.json").exists() and not (tmp_path / "x/summary.json").exists()
    loaded.clear()
    broken = None
    summary = run_module.run(s, "smoothing", tmp_path / "x")
    assert loaded == ["b", "c"] and summary["complete"] and summary["standard"] == "custom (test)"
    assert summary["scores"]["heldout_units"]["sessions"] == 3
    record = json.loads((tmp_path / "x/run.json").read_text())
    assert Standard.model_validate(record["settings"]) == s
    with pytest.raises(ValueError, match="different run"):
        run_module.run(s, "smoothing", tmp_path / "x", sessions=["a"])
    assert run_module.run(s, "smoothing", tmp_path / "y")["scores"] == summary["scores"]


def test_code_version_changes_with_the_source_and_works_without_git(tmp_path, monkeypatch):
    package = tmp_path / "src" / "nlb2"
    (package / "bench").mkdir(parents=True)
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(run_module, "__file__", str(package / "bench" / "run.py"))
    monkeypatch.setenv("PATH", str(tmp_path))  # No git program.
    texts = []
    for text in ("a = 1", "a = 2"):
        (package / "bench" / "baselines.py").write_text(text)
        texts.append(run_module._code_version())
    assert texts[0] != texts[1] and all("source" in t for t in texts)


def test_a_run_waits_for_another_process_with_the_same_file(monkeypatch, capsys):
    calls = []

    def download(files, cache):
        calls.append(files)
        if len(calls) < 3:
            raise Timeout("x.lock")
        return ["x"]

    monkeypatch.setattr(connectors, "download", download)
    monkeypatch.setattr(connectors.time, "sleep", lambda seconds: None)
    assert connectors._download(["file"], None) == ["x"] and len(calls) == 3
    assert capsys.readouterr().err.count("Waiting") == 1
