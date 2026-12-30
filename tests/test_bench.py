"""Rules of the benchmark layer, on synthetic data."""

import copy

import numpy as np
import pytest

pytest.importorskip("torch_brain")
from filelock import Timeout
from torch_brain.data import ArrayDict, Data, Interval, IrregularTimeSeries, RegularTimeSeries

from nlb2.bench import ContractError, Standard, available_standards, check, connectors, load_standard, lock, prepare
from nlb2.bench.session import Session, keep_units
from nlb2.data.splits import SPLITS


def recording(units=20, seconds=2000.0, trial=4.0):
    rng = np.random.default_rng(0)
    span = Interval(np.array([0.0]), np.array([seconds]))
    times = np.sort(rng.uniform(0, seconds, units * 2000))
    start = np.arange(5.0, seconds - 5, 10)
    t = np.arange(0, seconds, 0.02)
    irregular = np.arange(0, seconds, 0.033)
    return Data(
        domain=span,
        source=Data(dataset="ibl_bwb", session_id="s", subject_id="m", connector_version=1, clock="test"),
        recording=span,
        probes=ArrayDict(id=np.array(["p0", "p1"])),
        probe_invalid=Data(domain=span, p1=Interval(100., 101.)),
        units=ArrayDict(
            id=np.array([f"u{i}" for i in range(units)]), probe_id=np.array(["p0", "p1"] * (units // 2)),
            firing_rate=np.ones(units), depth=np.arange(units, dtype=float), quality=np.array(["good", "noise"] * (units // 2)),
        ),
        spikes=IrregularTimeSeries(times, unit_index=rng.permutation(len(times)) % units, domain=span),
        intervals=Data(
            domain=span,
            trials=Interval(
                start, start + trial, valid=np.arange(len(start)) % 7 != 0, event=start + 1.003,
                label=np.arange(len(start)) % 2,
            ),
        ),
        signals=Data(
            domain=span,
            regular=RegularTimeSeries(sampling_rate=50.0, domain_start=0.0, value=t.copy(), valid=t > 50),
            irregular=IrregularTimeSeries(
                irregular, value=irregular.copy(), valid=(irregular < 60) | (irregular > 70), domain=span,
            ),
        ),
        signal_info=ArrayDict(
            name=np.array(["regular", "irregular"]), unit=np.array(["s", "s"]), timestamp=np.array(["instant"] * 2),
        ),
    )


def standard(**changes):
    settings = {
        "name": "test", "task": "decoding", "dataset": "ibl_bwb",
        "split": {"rule": "chronological", "by": "trials"}, "windows": {"within": "trials"},
        "targets": {
            "regular": {"signal": "regular", "align": "trials.event"},
            "irregular": {"signal": "irregular"},
            "label": {"label": "trials.label", "align": "trials.event"},
        },
    }
    return Standard.model_validate({**settings, **changes})


def test_contract_passes_and_names_every_broken_rule():
    check(recording())
    data = recording()
    data.units.id[1] = data.units.id[0]
    data.spikes.unit_index[data.spikes.unit_index == 3] = 2
    data.signals.regular.value[-1] = np.nan
    data.source.clock = ""
    with pytest.raises(ContractError) as error:
        check(data)
    for text in ("source.clock", "units.id", "some units have no spike", "signals.regular"):
        assert text in str(error.value)
    data = recording()
    del data.probe_invalid
    with pytest.raises(ContractError, match="probe_invalid"):
        check(data)


def test_contract_accepts_a_wrong_source_rate_for_a_few_units():
    data = recording()
    data.units.firing_rate[:2] *= 100
    check(data)


def test_contract_finds_a_wrong_clock_or_time_unit():
    def scaled(x, factor, shift=0):
        x.start, x.end = x.start * factor + shift, x.end * factor + shift

    changes = {
        "spikes: cover": lambda d: setattr(d.spikes, "timestamps", d.spikes.timestamps / 1000),
        "firing_rate": lambda d: setattr(d.units, "firing_rate", d.units.firing_rate * 3),
        "spikes: outside": lambda d: setattr(d.spikes, "timestamps", d.spikes.timestamps + 5000),
        "intervals.trials: outside": lambda d: scaled(d.intervals.trials, 1000),
        "probe_invalid: outside": lambda d: scaled(d.probe_invalid.p1, 1, 9000),
        "signals.irregular: outside": lambda d: setattr(d.signals.irregular, "timestamps", d.signals.irregular.timestamps - 2000),
        "signals.irregular: only a regular": lambda d: d.signal_info.timestamp.__setitem__(1, "start"),
        "one-dimensional": lambda d: setattr(d.signals.regular, "value", np.ones((len(d.signals.regular.valid), 2))),
    }
    for message, change in changes.items():
        data = recording()
        data.signal_info.timestamp = data.signal_info.timestamp.astype("U9")
        change(data)
        with pytest.raises(ContractError, match=message):
            check(data)


def test_bin_labels_move_the_signal():
    """The value of each sample is its label, so the target shows which time the code reads."""
    def values(stamp, bin_ms):
        data = recording()
        data.signal_info.timestamp = np.array([stamp, "instant"])
        targets = {"x": {"signal": "regular"}}
        x = prepare(standard(targets=targets, windows={"within": "trials", "bin_ms": bin_ms}), data=data).target("x", "train")
        centers = x.starts[:, None] + (np.arange(x.values.shape[1]) + 0.5) * bin_ms / 1000
        return (x.values - centers)[x.valid]

    # Interpolation at the bin center: a bin of 20 ms that starts at t has its center at t + 10 ms.
    for stamp, expected in {"instant": 0.0, "start": -0.01, "end": 0.01}.items():
        np.testing.assert_allclose(values(stamp, 10), expected, atol=1e-9)
    # One sample per bin: an end label names the previous bin.
    np.testing.assert_allclose(values("end", 20) - values("start", 20)[: len(values("end", 20))], 0.02, atol=1e-9)


def test_counts_match_a_direct_histogram():
    s = prepare(standard(), data=recording())
    starts = s.windows["val"][0][:5]
    counts = s.counts(starts)
    t, u = s.data.spikes.timestamps, s.data.spikes.unit_index
    for i, start in enumerate(starts):
        edges = start + np.arange(51) * 0.02
        for unit in range(20):
            np.testing.assert_array_equal(counts[i, :, unit], np.histogram(t[u == unit], edges)[0])


def test_windows_and_targets_stay_inside_their_split():
    s = prepare(standard(), data=recording())
    trials = s.data.intervals.trials
    seen = []
    for name in SPLITS:
        lo, hi = s.splits[name].T
        for starts in (s.windows[name][0], s.target("regular", name).starts, s.target("label", name).starts):
            assert all(((lo <= x) & (x + 1 <= hi)).any() for x in starts)
        starts = s.windows[name][0]
        i = np.searchsorted(trials.start, starts, side="right") - 1
        assert trials.valid[i].all() and (starts + 1 <= trials.end[i] + 1e-9).all()
        seen.append(s.target("label", name).starts)
    assert len(np.unique(np.concatenate(seen))) == sum(map(len, seen))


def test_signal_values_and_validity():
    s = prepare(standard(), data=recording())
    x = s.target("regular", "train")
    edge = x.starts[:, None] + np.arange(50) * 0.02
    assert ((x.values - edge)[x.valid] > -1e-6).all() and ((x.values - edge)[x.valid] < 0.02).all()
    assert x.starts.min() > 45  # Windows with no valid sample are absent.
    y = s.target("irregular", "train")
    centers = y.starts[:, None] + (np.arange(50) + 0.5) * 0.02
    np.testing.assert_allclose(y.values[y.valid], centers[y.valid], atol=1e-9)
    assert not y.valid[(centers > 60) & (centers < 70)].any()


def test_events_are_summed_over_the_source_samples():
    data = recording()
    events = np.random.default_rng(0).poisson(0.3, len(data.signals.regular.value))
    data.signals.regular.value = events * 50.0
    data.signals.regular.valid[5000] = False
    for bin_ms in (20, 100):
        targets = {"x": {"signal": "regular", "events": True}}
        s = prepare(standard(targets=targets, windows={"within": "trials", "bin_ms": bin_ms}), data=data)
        x = s.target("x", "train")
        first = np.round(x.starts[:, None] * 50 + np.arange(s.standard.windows.bins) * bin_ms / 20).astype(int)
        expected = sum(events[first + k] for k in range(bin_ms // 20))
        np.testing.assert_array_equal(x.values[x.valid], expected[x.valid])
    s = prepare(standard(targets=targets, windows={"within": "trials", "bin_ms": 10}), data=data)
    with pytest.raises(ValueError, match="whole number of samples"):
        s.target("x", "train")


def test_unit_filters_and_failed_probes():
    data = recording()
    s = standard(units={"filters": ["depth >= 4", "quality == good"]})
    assert list(np.flatnonzero(keep_units(data, s))) == [4, 6, 8, 10, 12, 14, 16, 18]
    # The failure at 100-101 s is between two trials, so it drops no unit.
    drop = standard(units={"drop_failed_probes": True})
    assert keep_units(data, drop).all()
    data.probe_invalid.p1 = Interval(106., 107.)
    assert set(data.units.probe_id[keep_units(data, drop)]) == {"p0"}
    with pytest.raises(ValueError, match="filters out"):
        prepare(s, data=data)
    with pytest.raises(ValueError, match="No field 'rate'"):
        keep_units(data, standard(units={"filters": ["rate > 1"]}))


def test_lock_detects_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(lock, "STANDARDS", tmp_path)
    monkeypatch.setattr(Standard, "is_official", property(lambda self: True))
    monkeypatch.setattr(Standard, "session_ids", lambda self: ["s"])
    s = prepare(standard(), data=recording())
    with pytest.raises(lock.LockError, match="no lock file"):
        lock.verify(s)
    lock.write(s.standard, {"s": lock.describe(s)})
    assert lock.verify(prepare(standard(), data=recording())) == "locked"
    data = recording()
    data.intervals.trials.valid[3] = False
    with pytest.raises(lock.LockError, match="windows"):
        lock.verify(prepare(standard(), data=data))
    data = recording()
    data.intervals.trials.label[5] = 7
    with pytest.raises(lock.LockError, match="targets"):
        lock.verify(prepare(standard(), data=data))
    data = recording()
    data.signals.regular.value += 1
    with pytest.raises(lock.LockError, match="targets"):
        lock.verify(prepare(standard(), data=data))
    data = recording()
    data.spikes.unit_index = (data.spikes.unit_index + 1) % 20
    with pytest.raises(lock.LockError, match="spikes"):
        lock.verify(prepare(standard(), data=data))
    # The spikes and windows are the same here. Only the code that bins them is different.
    with monkeypatch.context() as patch:
        count = Session.counts
        patch.setattr(Session, "counts", lambda self, starts: np.roll(count(self, starts), 1, axis=1))
        with pytest.raises(lock.LockError, match="parts changed: counts_sha256, targets$"):
            lock.verify(prepare(standard(), data=recording()))
    s.data.source.session_id = "other"
    with pytest.raises(lock.LockError, match="not in the lock file"):
        lock.verify(s)
    monkeypatch.setattr(lock.CONNECTORS["ibl_bwb"], "VERSION", 99)
    with pytest.raises(lock.LockError, match="connector"):
        lock.read(s.standard)


def test_hash_does_not_depend_on_written_defaults():
    assert standard().digest == standard(sessions="all", units={"filters": []}).digest
    assert standard().digest != standard(sessions="eval").digest


def test_shipped_standards_are_locked_and_changes_are_custom():
    for name in available_standards():
        s = load_standard(name)
        assert s.name == name and s.is_official and s.label == name
        assert len(s.session_ids()) == len(set(s.session_ids())) > 0
        assert lock.read(s) is not None
        changed = s.model_copy(update={"split": s.split.model_copy(update={"gap_s": 21.0})})
        assert not changed.is_official and changed.label.startswith("custom")
        assert lock.verify(copy.copy(type("S", (), {"standard": changed}))) == "custom"


@pytest.mark.parametrize("changes", [
    {"heldout_fraction": 0.2}, {"targets": {}}, {"typo": 1}, {"windows": {"within": "trials", "bin_ms": 30}},
    {"units": {"filters": ["rate"]}}, {"sessions": []},
    {"split": {"rule": "interleaved", "by": "trials", "fractions": [0.6, 0.2, 0.2]}},
    {"split": {"rule": "blockwise", "by": "trials", "chunk_s": 60}},
    {"targets": {"x": {"signal": "regular", "offset_s": 1}}}, {"targets": {"x": {"label": "trials.label"}}},
    {"targets": {"x": {"label": "trials.label", "align": "trials.event", "events": True}}},
])
def test_bad_settings_fail(changes):
    with pytest.raises(ValueError):
        standard(**changes)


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


def test_edit_and_rerun_standalone_protocol(tmp_path):
    import yaml

    default = load_standard("ibl-cosmooth-v1-draft")
    body = default.model_dump(mode="json", exclude_none=True)
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(body))
    assert load_standard(path).is_official
    body["split"]["fractions"] = {"test": 0.1, "train": 0.7, "val": 0.2}
    body["heldout_seed"] = 17
    path.write_text(yaml.safe_dump(body))
    changed = load_standard(path)
    assert not changed.is_official and lock.read(changed) is None
    assert changed.split.fractions.train == 0.7
    assert changed.heldout_seed == 17
    assert Standard.model_validate(changed.model_dump(mode="json")) == changed


def test_custom_mask_does_not_change_time_splits():
    cfg = standard(task="co_smoothing", targets={}, heldout_fraction=0.2)
    first = prepare(cfg, data=recording())
    other = prepare(cfg.model_copy(update={"heldout_seed": 0}), data=recording())
    assert not np.array_equal(first.heldout, other.heldout)
    np.testing.assert_array_equal(other.heldout, prepare(other.standard, data=recording()).heldout)
    for k in SPLITS:
        np.testing.assert_array_equal(first.splits[k], other.splits[k])


@pytest.mark.parametrize("fractions", [
    {"train": 0.7, "test": 0.3},
    {"train": 0.7, "val": 0.2, "test": 0.2},
    {"train": 0.7, "val": 0.3, "test": 0},
    {"train": 0.7, "val": 0.2, "test": float("nan")},
    {"train": 0.7, "val": 0.2, "test": 0.1, "extra": 0.1},
])
def test_bad_fractions(fractions):
    with pytest.raises(ValueError):
        standard(split={"rule": "interleaved", "by": "trials", "fractions": fractions})


@pytest.mark.parametrize("bad", [
    {"rule": "published", "fractions": {"train": 0.4, "val": 0.2, "test": 0.4}},
    {"rule": "interleaved", "chunk_s": True},
    {"rule": "chronological", "gap_s": False},
    {"rule": "interleaved", "chunk_s": 0},
    {"rule": "interleaved", "chunk_s": 20, "gap_s": 20},
    {"rule": "interleaved", "pattern": ["train", "test", "val"]},
    {"rule": "chronological", "chunk_s": 300},
])
def test_inapplicable_or_invalid_split_settings(bad):
    with pytest.raises(ValueError):
        standard(split={"by": "trials", **bad})
