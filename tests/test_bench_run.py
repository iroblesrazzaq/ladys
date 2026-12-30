"""End-to-end LFADS smoke tests without a network or GPU."""

import csv
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from nlb2 import Experiment, load_experiment_config
from nlb2.bench import Standard, loaders, lock, prepare
from nlb2.bench.run import evaluate_lfads
from nlb2.cli import main
from nlb2.metrics import bits_per_spike
from nlb2.provenance import code_provenance
from tests.test_bench import recording, standard

RECIPE = Path("configs/experiment/real/ibl_bwb/lfads/smoke.yaml")


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    path = tmp_path / "s.h5"
    recording(seconds=255., trial=3.4).save(path)
    monkeypatch.setattr(loaders, "recording_path", lambda *args: path)
    monkeypatch.setattr(Standard, "session_ids", lambda self: ["s"])
    cfg = yaml.safe_load(RECIPE.read_text())
    protocol = standard(task="co_smoothing", targets={}, heldout_fraction=0.2,
                        windows={"within": "trials", "bin_ms": 100})
    cfg["dataset"].update(session="s", standard=protocol.model_dump(mode="json"))
    cfg["trainer"]["epochs"] = 2
    cfg["experiment"].update(output_dir=str(tmp_path), run_name="first")
    file = tmp_path / "recipe.yaml"
    file.write_text(yaml.safe_dump(cfg))
    return file


def test_run_and_replay_saved_config(recipe):
    a, b = recipe.parent / "first", recipe.parent / "second"
    assert main(["run", "-c", str(recipe)]) == 0
    saved = json.loads((a / "config.json").read_text())
    assert saved["model"]["readout_neurons"] == 20
    assert saved["model"]["dt"] == 0.1
    assert "custom (test)" in (a / "report.md").read_text()
    record = json.loads((a / "provenance.json").read_text())
    assert record["data"]["lock"] == "custom" and record["data"]["standard"] == "custom (test)"
    assert record["cpu_threads"] == torch.get_num_threads()
    assert record["code"]["versions"]["torch"] == version("torch")
    assert record["code"]["source_sha256"] == code_provenance()["source_sha256"]
    assert main(["run", "-c", str(a / "config.json"), "--run-name", "second"]) == 0

    def state(folder):
        return torch.load(folder / "model.pt", map_location="cpu", weights_only=True)

    left, right = state(a), state(b)
    assert left.keys() == right.keys()
    assert all(torch.equal(left[k], right[k]) for k in left)
    assert (a / "metrics.json").read_bytes() == (b / "metrics.json").read_bytes()
    metrics = json.loads((a / "metrics.json").read_text())
    assert set(metrics) == {"co_bps", "test_co_bps"}
    assert all(np.isfinite(v) for v in metrics.values())
    status = json.loads((a / "status.json").read_text())
    for key in ("best_eval", "last_eval"):
        assert set(status[key]["metrics"]) == {"co_bps"}
    with (a / "history.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and all("test_co_bps" not in r["metrics"] for r in rows)
    assert metrics["co_bps"] == max(json.loads(r["metrics"])["eval/co_bps"] for r in rows)
    for name in ("predictions.npz", "test_predictions.npz"):
        with np.load(a / name) as x, np.load(b / name) as y:
            assert not x["target_score_mask"].all()
            for key in x.files:
                np.testing.assert_array_equal(x[key], y[key])


@pytest.fixture
def locked(recipe, tmp_path, monkeypatch):
    """Ship the synthetic standard with a lock file that ``nlb2 bench lock`` would write."""
    monkeypatch.setattr(lock, "STANDARDS", tmp_path)
    monkeypatch.setattr(Standard, "is_official", property(lambda self: True))
    config = load_experiment_config(str(recipe)).dataset.standard
    expected = lock.describe(prepare(config, data=recording(seconds=255., trial=3.4)))
    lock.write(config, {"s": expected})
    return recipe, expected


def test_run_records_the_locked_session(locked):
    recipe, expected = locked
    assert main(["run", "-c", str(recipe)]) == 0
    record = json.loads((recipe.parent / "first" / "provenance.json").read_text())["data"]
    assert record["lock"] == "locked"
    assert record["session"] == {"id": "s", **expected}
    assert "Lock check: `locked`" in (recipe.parent / "first" / "report.md").read_text()


@pytest.mark.parametrize("part", ["spikes", "windows", "counts"])
def test_run_stops_before_training_if_the_lock_differs(locked, part, monkeypatch):
    recipe, _ = locked
    data = recording(seconds=255., trial=3.4)
    if part == "spikes":
        data.spikes.unit_index = (data.spikes.unit_index + 1) % 20
    elif part == "windows":
        data.intervals.trials.valid[3] = False
    else:  # The loader bins the same spikes in a different way.
        get = loaders._Windows.__getitem__
        monkeypatch.setattr(loaders._Windows, "__getitem__",
                            lambda self, i: {**get(self, i), "spikes": get(self, i)["spikes"] * 2})
    data.save(recipe.parent / "changed.h5")
    monkeypatch.setattr(loaders, "recording_path", lambda *args: recipe.parent / "changed.h5")
    with pytest.raises(lock.LockError, match=part):
        Experiment.from_config_path(recipe).run()
    assert not (recipe.parent / "first").exists()


def test_selection_callback_cannot_access_test(recipe, monkeypatch):
    monkeypatch.setattr(loaders.BenchmarkDataModule, "test_loader", lambda self: pytest.fail("read test"))
    reports = []
    result = Experiment.from_config_path(recipe).run(callback=reports.append)
    assert reports and all(set(r.metrics) == {"co_bps"} for r in reports)
    assert not (result.run_dir / "test_predictions.npz").exists()


def test_score_uses_heldout_counts_once_and_converts_hz():
    class Model:
        dt = 0.02
        device = "cpu"

        def eval(self):
            pass

        def predict_rates(self, x):
            assert x.shape == (1, 3, 1)
            return torch.tensor([[[1., 50.], [1., 1000.], [1., 5.]]])

    batch = {"spikes": torch.zeros(1, 3, 1), "heldout_spikes": torch.tensor([[[1.], [99.], [0.]]]),
             "score_mask": torch.tensor([[True, False, True]])}
    out = evaluate_lfads(Model(), [batch])
    expected = bits_per_spike(torch.tensor([[1.], [0.1]]), torch.tensor([[1.], [0.]]))
    assert out.metrics["co_bps"] == pytest.approx(expected)


def test_recipe_resolves_standard_and_checks_bin_width(tmp_path):
    config = load_experiment_config(str(RECIPE))
    assert config.model.dt == config.dataset.standard.windows.dt == 0.02
    assert config.dataset.standard.is_official
    body = yaml.safe_load(RECIPE.read_text())
    body["model"]["dt"] = 1
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(body))
    with pytest.raises(ValueError, match="bin width"):
        load_experiment_config(str(path))


def test_validation_loss_ignores_duplicate_bins(recipe):
    experiment = Experiment.from_config_path(recipe)
    model = experiment.build_model().eval()
    batch = next(iter(experiment.data.valid_loader()))
    mask = batch["score_mask"]
    assert (~mask).any()
    with torch.no_grad():
        output = model(batch["spikes"])
        before = model.loss(batch, output).total
        batch["heldout_spikes"][~mask] = 1_000
        assert torch.equal(model.loss(batch, output).total, before)


@pytest.mark.parametrize(("recipe", "session", "bins"), [
    ("allen_vcn/lfads/smoke", "757216464", 50),
    ("nlb/lfads/maze", "mc_maze", 140),
    ("nlb/lfads/maze", "mc_maze_small", 140),
    ("nlb/lfads/maze", "mc_maze_medium", 140),
    ("nlb/lfads/maze", "mc_maze_large", 140),
    ("nlb/lfads/reach", "mc_rtt", 120),
    ("nlb/lfads/reach", "area2_bump", 120),
])
def test_session_recipes_resolve_and_roundtrip(recipe, session, bins):
    from nlb2.config import experiment_config_from_dict
    from nlb2.experiment import experiment_config_to_dict

    body = yaml.safe_load(Path(f"configs/experiment/real/{recipe}.yaml").read_text())
    body["dataset"]["session"] = session
    config = experiment_config_from_dict(body)
    data = Experiment(config).data
    assert isinstance(data, loaders.BenchmarkDataModule)
    assert data.config.is_official and data.session_id == session
    assert data.n_time == bins
    assert config.model.dt == (0.02 if bins == 50 else 0.005)
    assert experiment_config_from_dict(experiment_config_to_dict(config)) == config


def test_legacy_allen_group_keeps_existing_loader():
    from nlb2.config import experiment_config_from_dict
    from nlb2.data import DataModule

    config = experiment_config_from_dict({
        "dataset": {"name": "allen_vcn", "group": "flash_bo_top"},
        "model": {"name": "lfads"},
    })
    assert type(Experiment(config).data) is DataModule


@pytest.mark.parametrize("override", [
    {"heldout_field": None, "heldout_fraction": 0.2},
    {"split": {"rule": "chronological", "by": "windows"}},
    {"windows": {"within": "windows", "length_s": 0.7, "bin_ms": 20}},
    {"windows": {"within": "windows", "length_s": 0.6, "bin_ms": 5}},
])
def test_nlb_rejects_reassignment_of_published_targets(override):
    from nlb2.bench import load_standard
    from nlb2.bench.run import SessionConfig

    standard = load_standard("nlb-maze-cosmooth-v1-draft").model_dump()
    with pytest.raises(ValueError, match="published windows"):
        SessionConfig(name="nlb", session="mc_maze", standard={**standard, **override})
