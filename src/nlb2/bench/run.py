"""Single-session co-smoothing through the existing build, fit and evaluation paths."""

from math import isclose
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from nlb2.metrics import EvaluationResult, bits_per_spike, evaluate_model
from nlb2.models.lfads import LFADS, LFADSConfig
from nlb2.preprocessing import PreprocessingConfig

from .connectors import nlb
from .loaders import BenchmarkDataModule
from .standard import Standard, load_standard

# The field that holds each model's bin width, and its units per second. None: the model has no such field.
BIN_WIDTH = {
    "lfads": ("dt", 1), "kalman": ("dt", 1), "cassm": ("dt", 1),
    "gpfa": ("bin_width", 1000), "bgpfa": ("binsize", 1000), "smoothing": ("bin_size_ms", 1000),
    "ndt": None, "stndt": None, "langevin_flow": None,
}
# These models have continuous observations, so they can use smoothed or transformed counts.
CONTINUOUS = ("gpfa", "kalman", "cassm")
UNSUPPORTED = {
    "ilqr_vae": "its encoder reads the held-out units during training, and this protocol hides them",
    "mint": "it needs trials that are aligned to a condition",
    "psth": "it needs trials that are aligned to a condition",
}


class SessionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Literal["ibl_bwb", "allen_vcn", "nlb"]
    session: str
    standard: Standard
    seed: int = 42
    num_workers: int = Field(0, ge=0)
    score_test: bool = False

    @field_validator("standard", mode="before")
    @classmethod
    def resolve(cls, value):
        return load_standard(value) if isinstance(value, str) else value

    @model_validator(mode="after")
    def check_session(self):
        if self.standard.dataset != self.name or self.standard.task != "co_smoothing":
            raise ValueError(f"Expected a co-smoothing standard for {self.name}")
        if self.session not in self.standard.session_ids():
            raise ValueError(f"{self.session} is outside {self.standard.name}")
        if self.name == "nlb":
            self._check_published_targets()
        return self

    def _check_published_targets(self):
        # Held-out test units have only published counts, in these windows and bins.
        if self.session not in nlb.WINDOWS:
            raise ValueError(f"No fixed NLB windows for {self.session}")
        _, start, end = nlb.WINDOWS[self.session]
        split, windows = self.standard.split, self.standard.windows
        if (
            split.rule != "published" or split.by != "windows" or windows.within != "windows"
            or self.standard.heldout_field != "heldout" or windows.dt != nlb.BIN_S
            or windows.length_s != end - start
        ):
            raise ValueError("NLB requires its published windows, 5 ms bins and held-out units")

    def resolve_model(self, model):
        """Give the model the standard's bin width. Reject models that do not fit the protocol."""
        name = model.name
        if name not in BIN_WIDTH:
            reason = UNSUPPORTED.get(name, "nobody has checked it with this protocol")
            raise ValueError(f"Standard-based co-smoothing does not support {name}: {reason}")
        if getattr(model, "fwd_steps", 0) or getattr(model, "output_mode", None) == "heldin":
            raise ValueError(f"{name} must predict all units and no future bins")
        if BIN_WIDTH[name] is None:
            return model
        field, scale = BIN_WIDTH[name]
        width = round(self.standard.windows.dt * scale, 9)
        if field in model.model_fields_set and not isclose(getattr(model, field), width):
            raise ValueError(f"Model {field} must match the standard's bin width ({width:g})")
        return model.model_copy(update={field: width})

    def resolve_preprocessing(self, preprocessing, model):
        """Give each smoothing step the standard's bin width. Count models need raw counts."""
        if not preprocessing.observations:
            return preprocessing
        if model.name not in CONTINUOUS:
            raise ValueError(f"{model.name} co-smoothing requires unprocessed counts")
        width = round(self.standard.windows.dt * 1000, 9)
        steps = []
        for step in preprocessing.observations:
            if step.name == "smooth_firing_rate":
                if "sampling_precision" in step.model_fields_set and not isclose(step.sampling_precision, width):
                    raise ValueError(f"sampling_precision must match the standard's bin width ({width:g})")
                step = step.model_copy(update={"sampling_precision": width})
            steps.append(step)
        return PreprocessingConfig(observations=steps)

    def module(self, config):
        if config.save_training_state:
            raise ValueError("Resuming the benchmark window sampler is not supported yet")
        return BenchmarkDataModule(
            self.standard, self.session, seed=self.seed, num_workers=self.num_workers,
            batch_size=config.batch_size, pin_memory=torch.device(config.trainer.device).type == "cuda",
            preprocessing=self.resolve_preprocessing(config.preprocessing, config.model),
        )


def build_model(config, data):
    """Build a registered model for the session. Return it with its resolved config."""
    if isinstance(config, LFADSConfig):
        return build_lfads(config, data)
    if "output_neurons" in type(config).model_fields:
        # These models read the visible units and are trained to predict all of them.
        width = sum(map(len, data.unit_ids))
        if config.output_neurons not in (None, width):
            raise ValueError(f"{config.name} must predict all {width} units of the session")
        config = config.model_copy(update={"output_neurons": width})
    build_from_data = getattr(config, "build_from_data", None)
    model = build_from_data(data) if callable(build_from_data) else config.build(data.n_neurons, data.n_time)
    return model, config


class _UniqueBins:
    """Hide the held-out counts of repeated bins. Readouts and metrics skip non-finite targets."""

    def __init__(self, loader):
        self.loader = loader

    def __iter__(self):
        for batch in self.loader:
            repeated = ~batch["score_mask"].unsqueeze(-1)
            yield {**batch, "heldout_spikes": batch["heldout_spikes"].masked_fill(repeated, float("nan"))}


def evaluate_session(model, loader, data, device):
    """Score held-out units. Fit any readout on the training split only."""
    if isinstance(model, LFADS):
        return evaluate_lfads(model, loader)
    result = evaluate_model(
        model, _UniqueBins(loader), device, train_loader=_UniqueBins(data.train_loader(shuffle=False)),
    )
    # Save the same arrays as LFADS: expected counts, observed counts and the scoring mask.
    result.predictions["counts"] = result.predictions.pop("rates")
    spikes, mask = zip(*((batch["heldout_spikes"], batch["score_mask"]) for batch in loader))
    result.targets = {"spikes": torch.cat(spikes).numpy(), "score_mask": torch.cat(mask).numpy()}
    return result


def build_lfads(config, data):
    """The encoder always sees held-in units. Train the readout on all units."""
    visible, hidden = data.unit_ids
    width = len(visible) + len(hidden)
    if config.readout_neurons not in (None, width) or config.reconstruction_time_steps not in (None, data.n_time):
        raise ValueError("LFADS must reconstruct every unit and time bin of the session")
    config = config.model_copy(update={"readout_neurons": width})
    model = config.build(data.n_neurons, data.n_time)
    if config.initialize_log_rate_bias:
        # Use each training bin once, including hidden targets. Leave the random sampler untouched.
        total = torch.zeros(width, dtype=torch.float64)
        bins = 0
        for batch in data.train_loader(shuffle=False):
            counts = torch.cat([batch["spikes"], batch["heldout_spikes"]], dim=-1)[batch["score_mask"]]
            total += counts.sum(0)
            bins += len(counts)
        model.initialize_log_rate_bias_from_counts((total / bins).reshape(1, 1, -1))
    return model, config


@torch.no_grad()
def evaluate_lfads(model, loader):
    """Score held-out expected counts on unique bins, pooling the whole split."""
    model.eval()
    predictions, targets, masks = [], [], []
    for batch in loader:
        visible = batch["spikes"].to(model.device)
        rates = model.predict_rates(visible)[..., visible.shape[-1]:]
        predictions.append(rates.cpu() * model.dt)
        targets.append(batch["heldout_spikes"])
        masks.append(batch["score_mask"])
    counts, spikes, mask = map(torch.cat, (predictions, targets, masks))
    if counts.shape != spikes.shape or not torch.isfinite(counts[mask]).all():
        raise ValueError("Expected finite predictions for every held-out unit")
    return EvaluationResult(
        metrics={"co_bps": bits_per_spike(counts[mask], spikes[mask])},
        predictions={"counts": counts.numpy()},
        targets={"spikes": spikes.numpy(), "score_mask": mask.numpy()},
    )
