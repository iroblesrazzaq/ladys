"""Registered models on one standardized session, without a network or GPU."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from nlb2 import Experiment, load_experiment_config
from nlb2.bench import Standard, loaders
from nlb2.bench.run import _UniqueBins, evaluate_session
from nlb2.config import experiment_config_from_dict
from nlb2.experiment import experiment_config_to_dict
from nlb2.metrics import bits_per_spike
from nlb2.preprocessing import smooth_firing_rate
from tests.test_bench import recording, standard

BIN_S, VISIBLE, HIDDEN = 0.1, 16, 4
RUNS = {
    "ndt": {}, "stndt": {}, "langevin_flow": {}, "smoothing": {},
    "gpfa": {}, "gpfa_em": {"optimization": {"name": "em"}}, "kalman": {},
    "cassm": {"projection_dim": 8}, "bgpfa": {},
}
WIDTHS = {"gpfa": ("bin_width", 100.0), "bgpfa": ("binsize", 100.0), "smoothing": ("bin_size_ms", 100.0),
          "kalman": ("dt", BIN_S), "cassm": ("dt", BIN_S)}
SMOOTH = [{"name": "smooth_firing_rate", "kern_sd_ms": 200.0}]


@pytest.fixture
def body(tmp_path, monkeypatch):
    path = tmp_path / "s.h5"
    recording(seconds=255., trial=3.4).save(path)
    monkeypatch.setattr(loaders, "recording_path", lambda *args: path)
    monkeypatch.setattr(Standard, "session_ids", lambda self: ["s"])
    protocol = standard(task="co_smoothing", targets={}, heldout_fraction=0.2,
                        windows={"within": "trials", "bin_ms": 100})

    def make(run, observations=(), **model):
        name = run.removesuffix("_em")
        config = yaml.safe_load(Path(f"configs/model/{name}.yaml").read_text())
        if name in WIDTHS:
            config.pop(WIDTHS[name][0], None)  # The standard sets it.
        config.update({**RUNS.get(run, {}), **model})
        return {
            "dataset": {"name": "ibl_bwb", "session": "s", "standard": protocol.model_dump(mode="json"),
                        "score_test": True},
            "model": config, "preprocessing": {"observations": list(observations)},
            "trainer": {"device": "cpu", "batch_size": 256, "epochs": 1, "live_eval_interval": 1},
            "experiment": {"output_dir": str(tmp_path), "run_name": "run", "training_seed": 17,
                           "evaluation_seed": 23, "save_plots": False},
        }
    return make


def experiment(body):
    return Experiment(experiment_config_from_dict(body))


@pytest.mark.parametrize("run", RUNS)
def test_model_runs_and_scores_unique_heldout_bins(body, run, tmp_path):
    result = experiment(body(run)).run()
    assert {"co_bps", "test_co_bps"} <= set(result.metrics)
    saved = json.loads((tmp_path / "run" / "config.json").read_text())
    name = run.removesuffix("_em")
    if name in WIDTHS:
        assert saved["model"][WIDTHS[name][0]] == WIDTHS[name][1]
    else:
        assert saved["model"]["output_neurons"] == VISIBLE + HIDDEN
    # Recompute both scores from the saved arrays and independent raw counts.
    data = Experiment(load_experiment_config(str(tmp_path / "run" / "config.json"))).data
    data.setup()
    for file, loader, key in (("predictions", data.valid_loader(), "co_bps"),
                              ("test_predictions", data.test_loader(), "test_co_bps")):
        with np.load(tmp_path / "run" / f"{file}.npz") as arrays:
            counts, spikes = (torch.from_numpy(arrays[k]) for k in ("pred_counts", "target_spikes"))
            mask = torch.from_numpy(arrays["target_score_mask"])
        raw = torch.cat([batch["heldout_spikes"] for batch in loader])
        assert torch.equal(spikes, raw) and not mask.all()
        assert counts.shape == raw.shape and raw.shape[-1] == HIDDEN
        assert result.metrics[key] == pytest.approx(float(bits_per_spike(counts[mask], raw[mask])), abs=1e-5)


@pytest.mark.parametrize("run", ["ndt", "kalman"])
def test_saved_config_replays_the_run(body, run, tmp_path):
    observations = SMOOTH if run == "kalman" else ()
    first = experiment(body(run, observations)).run()
    saved = json.loads((tmp_path / "run" / "config.json").read_text())
    if observations:
        assert saved["preprocessing"]["observations"][0]["sampling_precision"] == 100.0
    saved["experiment"]["run_name"] = "again"
    config = experiment_config_from_dict(saved)
    assert experiment_config_from_dict(experiment_config_to_dict(config)) == config
    assert Experiment(config).run().metrics == first.metrics


@pytest.mark.parametrize("run", [r for r in RUNS if r != "gpfa_em"])
def test_scores_ignore_repeated_bins_and_inputs_exclude_hidden_units(body, run):
    """Neither the readout fit nor the score may use a bin twice. Predictions may not use hidden counts."""
    exp = experiment(body(run))
    model = exp.build_model()
    exp.trainer.fit(model=model, strategy=_strategy(exp), train_loader=exp.data.train_loader(shuffle=False))
    train, valid = exp.data.train_loader(shuffle=False), exp.data.valid_loader()

    def score(edit_train, edit_valid):
        class Data:
            def train_loader(self, shuffle):
                assert not shuffle
                return [edit_train(dict(b)) for b in train]

        torch.manual_seed(0)
        return evaluate_session(model, [edit_valid(dict(b)) for b in valid], Data(), "cpu")

    def repeated(batch):
        counts = batch["heldout_spikes"].clone()
        assert (~batch["score_mask"]).any()
        counts[~batch["score_mask"]] = 1_000
        return {**batch, "heldout_spikes": counts}

    base = score(dict, dict)
    assert score(repeated, repeated).metrics == base.metrics
    shuffled = score(dict, lambda b: {**b, "heldout_spikes": b["heldout_spikes"].flip(0)})
    for key, value in base.predictions.items():
        np.testing.assert_array_equal(value, shuffled.predictions[key])
    assert shuffled.metrics["co_bps"] != base.metrics["co_bps"]


def _strategy(exp):
    from nlb2.training.strategies import build_strategy

    return build_strategy(exp.config.model.optimization)


def test_unique_bins_keeps_other_fields_and_can_restart():
    batch = {"spikes": torch.ones(1, 2, 3), "score_mask": torch.tensor([[False, True]]),
             "heldout_spikes": torch.ones(1, 2, 1)}
    unique = _UniqueBins([batch])
    for _ in range(2):
        [out] = unique
        assert out["spikes"] is batch["spikes"]
        assert out["heldout_spikes"].isnan().tolist() == [[[True], [False]]]
    assert batch["heldout_spikes"].isfinite().all()


def test_preprocessing_changes_only_visible_inputs(body):
    raw, smooth = experiment(body("kalman")).data, experiment(body("kalman", SMOOTH)).data
    raw.setup(), smooth.setup()
    assert raw.check_lock() == smooth.check_lock()  # The lock check reads raw counts.
    for name in ("train_loader", "valid_loader", "test_loader"):
        left, right = next(iter(getattr(raw, name)())), next(iter(getattr(smooth, name)()))
        assert torch.equal(right["raw_spikes"], left["spikes"])
        assert torch.equal(right["heldout_spikes"], left["heldout_spikes"])
        assert torch.equal(right["score_mask"], left["score_mask"])
        torch.testing.assert_close(right["spikes"], smooth_firing_rate(left["spikes"], 100., 200.))
        assert not torch.equal(right["spikes"], left["spikes"])


def test_targets_keep_the_unit_order(body):
    """The full readout is visible then hidden, the order of the loss targets and unit_ids."""
    exp = experiment(body("ndt"))
    model = exp.build_model()
    batch = next(iter(exp.data.valid_loader()))
    full = torch.cat([batch["spikes"], batch["heldout_spikes"]], dim=-1)
    visible, hidden = exp.data.unit_ids
    assert (len(visible), len(hidden)) == (VISIBLE, HIDDEN)
    source = recording(seconds=255., trial=3.4)  # An independent copy of the raw spikes
    rows = [list(source.units.id).index(unit) for unit in (*visible, *hidden)]
    times, start = source.spikes.timestamps, float(batch["start"][0])
    inside = (times >= start) & (times < start + exp.data.n_time * BIN_S)
    expected = np.bincount(source.spikes.unit_index[inside], minlength=len(rows))[rows]
    np.testing.assert_array_equal(full[0].sum(0), expected)
    assert model.output_neurons == full.shape[-1]


@pytest.mark.parametrize("run", WIDTHS)
def test_conflicting_bin_width_fails(body, run):
    with pytest.raises(ValueError, match="bin width"):
        experiment(body(run, **{WIDTHS[run][0]: WIDTHS[run][1] / 2}))


@pytest.mark.parametrize(("run", "observations", "model", "message"), [
    ("ilqr_vae", (), {}, "reads the held-out units"),
    ("mint", (), {}, "aligned to a condition"),
    ("psth", (), {}, "aligned to a condition"),
    ("ndt", SMOOTH, {}, "unprocessed counts"),
    ("smoothing", SMOOTH, {}, "unprocessed counts"),
    ("kalman", [{**SMOOTH[0], "sampling_precision": 20.0}], {}, "bin width"),
    ("ndt", (), {"output_mode": "heldin"}, "all units"),
    ("ndt", (), {"fwd_steps": 2}, "no future bins"),
])
def test_incompatible_combinations_fail_before_loading_data(body, run, observations, model, message):
    with pytest.raises(ValueError, match=message):
        experiment(body(run, observations, **model))


def test_model_must_predict_every_unit(body):
    with pytest.raises(ValueError, match="all 20 units"):
        experiment(body("ndt", output_neurons=16)).build_model()


@pytest.mark.parametrize("run", ["ndt", "smoothing"])
def test_callback_runs_never_read_test(body, run, monkeypatch):
    monkeypatch.setattr(loaders.BenchmarkDataModule, "test_loader", lambda self: pytest.fail("read test"))
    result = experiment(body(run)).run(callback=lambda report: None)
    assert "test_co_bps" not in result.metrics


PER_BIN = ("ndt", "stndt", "langevin_flow", "smoothing")


def _validate(exp, model, batches):
    return exp.trainer.validate(model, _strategy(exp), batches, 0, torch.device("cpu"))


@pytest.mark.parametrize("batch_size", [256, 7, 1])
@pytest.mark.parametrize("run", [*PER_BIN, "stndt_ensemble"])
def test_validation_loss_counts_each_bin_once(body, run, batch_size):
    """The loss is one mean over the unique bins. The model still reads each full window."""
    ensemble = run == "stndt_ensemble"
    exp = experiment(body("stndt", ensemble=True) if ensemble else body(run))
    model = exp.build_model().eval()
    exp.data.batch_size = batch_size
    batches = list(exp.data.valid_loader())
    members = model.members if ensemble else [model]  # An ensemble loss is the mean of its members' losses.
    nll, rows, inputs = 0.0, 0, []
    with torch.no_grad():
        for batch in batches:
            target = batch["spikes"]
            if run != "smoothing":
                target = torch.cat([target, batch["heldout_spikes"]], -1)
            for member in members:
                rates = member(batch["spikes"]).rates.clamp_min(1e-9)
                terms = (rates - target * rates.log())[batch["score_mask"]].double()
                nll, rows = nll + terms.sum(), rows + terms.numel()
    hook = model.register_forward_pre_hook(lambda _, args: inputs.append(args[0].clone()))
    report = _validate(exp, model, batches)
    hook.remove()
    assert any(not batch["score_mask"].all() for batch in batches)
    assert report.loss == pytest.approx(float(nll / rows), rel=1e-5)
    assert all(torch.equal(x, batch["spikes"]) for x, batch in zip(inputs, batches, strict=True))


def test_plateau_scheduler_reads_the_unique_bin_loss(body):
    """Extreme counts in repeated bins must not reach ReduceLROnPlateau."""
    recipe = next(Path("configs/experiment/real/mc_maze/langevin_flow").glob("*.yaml"))
    optimization = yaml.safe_load(recipe.read_text())["model"]["optimization"]
    exp = experiment(body("langevin_flow", optimization=optimization))
    model, strategy = exp.build_model(), _strategy(exp)
    strategy.setup(model)
    assert isinstance(strategy.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
    batches = list(exp.data.valid_loader())
    base = exp.trainer.validate(model, strategy, batches, 0, torch.device("cpu"))
    edited = [{**b, "heldout_spikes": b["heldout_spikes"].masked_fill(~b["score_mask"][..., None], 1_000)}
              for b in batches]
    result = exp.trainer.validate(model, strategy, edited, 0, torch.device("cpu"))
    strategy.on_validation_end(model, 0, result)
    assert result.loss == base.loss == strategy.scheduler.best


@pytest.mark.parametrize("run", PER_BIN)
def test_only_validation_with_repeated_bins_changes(body, run):
    """The training loss, and the validation loss without repeated bins, keep their old values."""
    exp = experiment(body(run))
    model = exp.build_model()
    batch = next(iter(exp.data.valid_loader()))
    legacy = {key: value for key, value in batch.items() if key != "score_mask"}  # As in the older recipes.
    full = {**batch, "score_mask": torch.ones_like(batch["score_mask"])}

    def loss(training, batch):
        model.train(training)
        torch.manual_seed(0)
        return model.loss(batch, model(batch["spikes"])).total

    assert torch.equal(loss(True, batch), loss(True, legacy))
    torch.testing.assert_close(loss(False, full), loss(False, legacy))
    assert not torch.equal(loss(False, batch), loss(False, legacy))


def test_bgpfa_difference_from_older_loaders_is_random_state(body):
    """A DataLoader without its own generator takes one global random number for each pass.

    bGPFA samples from the same global state, so equal windows and seeds give another fit there.
    """
    from torch.utils.data import DataLoader

    exp = experiment(body("bgpfa"))
    exp.data.setup()
    ours = exp.data.train_loader(shuffle=False)

    def fit(loader):
        torch.manual_seed(0)
        model = exp.build_model()
        exp.trainer.fit(model=model, strategy=_strategy(exp), train_loader=loader)
        return torch.cat([value.flatten() for value in model.state_dict().values() if value.is_floating_point()])

    def older(**kwargs):
        return DataLoader(ours.dataset, batch_size=ours.batch_size, collate_fn=ours.collate_fn, **kwargs)

    state = torch.get_rng_state()
    list(ours)
    assert torch.equal(torch.get_rng_state(), state)
    base = fit(ours)
    assert torch.equal(base, fit(older(generator=torch.Generator())))
    assert not torch.equal(base, fit(older()))
