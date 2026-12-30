"""Single-session co-smoothing through the existing LFADS trainer."""

from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from nlb2.metrics import EvaluationResult, bits_per_spike
from nlb2.models.lfads import LFADSConfig

from .connectors import nlb
from .loaders import BenchmarkDataModule
from .standard import Standard, load_standard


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
        # The connector inserts the published held-out counts at bin centers.
        # Changing the mask or reassigning trials could expose them as inputs.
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
        if not isinstance(model, LFADSConfig):
            raise TypeError("Standard-based experiments currently support LFADS")
        dt = self.standard.windows.dt
        if "dt" in model.model_fields_set and model.dt != dt:
            raise ValueError("Model dt must match the standard's bin width")
        return model.model_copy(update={"dt": dt})

    def module(self, config):
        if config.preprocessing.observations:
            raise ValueError("LFADS co-smoothing requires unprocessed counts")
        if config.save_training_state:
            raise ValueError("Resuming the benchmark window sampler is not supported yet")
        return BenchmarkDataModule(
            self.standard, self.session, seed=self.seed, num_workers=self.num_workers,
            batch_size=config.batch_size, pin_memory=torch.device(config.trainer.device).type == "cuda",
        )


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
