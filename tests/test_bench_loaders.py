"""Shared loader semantics for in-memory and lazy torch_brain sessions."""

import numpy as np
import pytest
import torch
from torch_brain.batching import pad

from nlb2.bench import BenchmarkDataModule, Standard, loaders, lock, prepare
from nlb2.bench.session import keep_units
from nlb2.models.lfads import LFADSConfig
from nlb2.training.strategies import GradientStrategy
from tests.test_bench import recording, standard


@pytest.fixture
def module(tmp_path, monkeypatch):
    # Include a short tail, which needs a deterministic score mask.
    raw = recording(seconds=255., trial=3.4)
    raw.intervals.trials.split = np.resize(["train", "val", "test"], len(raw.intervals.trials))
    path = tmp_path / "s.h5"
    raw.save(path)
    monkeypatch.setattr(loaders, "recording_path", lambda *args: path)
    monkeypatch.setattr(Standard, "session_ids", lambda self: ["s"])

    def build(config=None, **kwargs):
        if config is None:
            config = standard(task="co_smoothing", targets={}, heldout_fraction=0.2)
        data = BenchmarkDataModule(config, "s", batch_size=8, **kwargs)
        data.setup()
        return data

    return build


@pytest.mark.parametrize("in_memory", [False, True])
def test_lock_check_hashes_the_filtered_units_and_stays_lazy(module, in_memory):
    config = standard(task="co_smoothing", targets={}, heldout_fraction=0.2,
                      units={"filters": ["probe_id == p0"]})
    data = module(config, in_memory=in_memory)
    raw = recording(seconds=255., trial=3.4)
    raw.intervals.trials.split = np.resize(["train", "val", "test"], len(raw.intervals.trials))
    keep = keep_units(raw, config)
    assert 0 < keep.sum() < len(keep)
    raw.units = raw.units.select_by_mask(keep)
    raw.spikes = raw.spikes.select_by_mask(keep[raw.spikes.unit_index])
    raw.spikes.unit_index = (np.cumsum(keep) - 1)[raw.spikes.unit_index]
    record = data.check_lock()
    assert record["lock"] == "custom"
    assert record["session"] == {"id": "s", **lock.describe(prepare(config, data=raw))}
    assert (data.train_dataset.events is None) == (not in_memory)


def test_epochs_are_seeded_and_lazy_matches_memory(module):
    def epochs(data):
        loader = data.train_loader()
        return [list(loader) for _ in range(2)]

    lazy = epochs(module())
    ram = epochs(module(in_memory=True))
    assert not torch.equal(lazy[0][0]["start"], lazy[1][0]["start"])
    assert not torch.equal(lazy[0][0]["start"], next(iter(module(seed=7).train_loader()))["start"])
    for x, y in zip(lazy, ram, strict=True):
        for a, b in zip(x, y, strict=True):
            for key in a:
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


@pytest.mark.parametrize("in_memory", [False, True])
def test_eval_matches_locked_order_masks_and_counts(module, in_memory):
    data = module(in_memory=in_memory)
    ref = prepare(data.config, data=recording(seconds=255., trial=3.4))
    for split, loader in [("val", data.valid_loader()), ("test", data.test_loader())]:
        batches = list(loader)
        starts, mask = ref.windows[split]
        counts = ref.counts(starts)
        assert not mask.all()
        for key, expected in [("score_mask", mask), ("start", starts),
                              ("spikes", counts[:, :, ~ref.heldout]),
                              ("heldout_spikes", counts[:, :, ref.heldout])]:
            np.testing.assert_array_equal(torch.cat([b[key] for b in batches]), expected)


def test_transform_receives_only_visible_events(module):
    data = module(standard(task="co_smoothing", targets={}, heldout_fraction=0.2,
                           units={"filters": ["depth >= 4"]}))
    visible, hidden = data.unit_ids
    assert len(visible) + len(hidden) == 16

    def tokens(view):
        assert set(view.keys()) == {"spikes", "session", "units"}
        np.testing.assert_array_equal(view.units.id, visible)
        t, u = view.spikes.timestamps, view.spikes.unit_index
        assert (t >= 0).all() and (t < 1).all()
        return {"t": pad(t), "u": pad(u), "n": len(u)}

    batch = next(iter(data.test_loader(transform=tokens)))
    x = batch["spikes"]
    ref = next(iter(data.test_loader()))
    for i, n in enumerate(x["n"]):
        idx = (x["t"][i, :n] / 0.02).long() * len(visible) + x["u"][i, :n]
        got = torch.bincount(idx, minlength=50 * len(visible))
        assert torch.equal(got, ref["spikes"][i].flatten())
    assert torch.equal(batch["heldout_spikes"], ref["heldout_spikes"])


def test_target_windows_and_labels(module):
    data = module(standard())
    ref = prepare(data.config, data=recording(seconds=255., trial=3.4))
    for name in data.config.targets:
        target = ref.target(name, "test")
        batches = list(data.target_loader(name, "test"))
        for key, expected in [("start", target.starts), ("target", target.values), ("score_mask", target.valid)]:
            np.testing.assert_array_equal(torch.cat([b[key] for b in batches]), expected)


def test_existing_gradient_step(module):
    data = module()
    model = LFADSConfig(readout_neurons=20, dt=0.02).build(data.n_neurons, data.n_time)
    strategy = GradientStrategy()
    strategy.setup(model)
    batch = next(iter(data.train_loader(transform=model.input_transform())))
    result = strategy.step(model, batch, epoch=0)
    assert result.batch_size == 8 and np.isfinite(result.loss)


def test_published_windows_only_shuffle(module):
    config = standard(split={"rule": "published", "by": "trials", "gap_s": 0})
    data = module(config)
    loader = data.train_loader()
    expected = data.train_dataset.starts
    for _ in range(2):
        starts = torch.cat([b["start"] for b in loader]).numpy()
        np.testing.assert_array_equal(np.sort(starts), expected)
