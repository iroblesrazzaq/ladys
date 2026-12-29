"""Score a model: train on train, choose on validation, score on test.

A model is a function ``encode(counts, starts)``. ``counts`` is a (window, bin, unit) array and
``starts`` holds the window start times. It returns one of these:

- ``Rates``: its own firing rates for all units. Co-smoothing scores the held-out rates as they
  are. Behavior is decoded from the rates.
- An array of (window, bin, feature). A readout from the features is fitted on train.

If ``encode`` has a method ``fit(counts, starts, heldout)``, it is called first, one time, with
the train windows. There ``counts`` has all units, also the held-out ones: a model learns in
training how the held-out units relate to the others. After that, ``encode`` gets only the
held-in units in co-smoothing, so the model must infer the held-out units from them.
"""

from dataclasses import dataclass

import numpy as np
import torch

from . import metrics, readout

POOLS = (1, 5)  # A label readout sees the window mean, or the means of five equal parts.
MIN_RATE = 1e-9  # Spikes per bin. NLB'21 uses the same floor for a rate of zero.


@dataclass(frozen=True)
class Rates:
    """A model's own firing rates, in spikes per bin."""

    values: object  # (window, bin, unit), with all units in the order of the session


def evaluate(session, encoders, device="cpu"):
    """Return {target: scores}. ``encoders`` maps a setting name to an ``encode`` function.

    The setting and the penalty with the best validation score win, separately for each
    target. Test scores never influence a choice.
    """
    trainable = [encode for encode in encoders.values() if hasattr(encode, "fit")]
    if trainable:
        starts, _ = session.windows["train"]
        for encode in trainable:
            encode.fit(session.counts(starts), starts, session.heldout)
    if session.standard.task == "co_smoothing":
        return {"heldout_units": _co_smoothing(session, encoders, device)}
    out = {}
    for name in session.standard.targets:
        out[name] = None if session.missing(name) else _decoding(session, name, encoders, device)
    return out


def _co_smoothing(session, encoders, device):
    held = session.heldout
    counts = {k: session.counts(starts) for k, (starts, _) in session.windows.items()}
    parts = {k: (starts, counts[k][..., ~held]) for k, (starts, _) in session.windows.items()}
    scored = {k: mask for k, (_, mask) in session.windows.items()}
    target = {k: counts[k][..., held][scored[k]] for k in counts}

    def own(rates, _):
        if rates.shape[-1] != len(held):
            raise ValueError(f"Rates must have all {len(held)} units, not {rates.shape[-1]}")
        return [(None, lambda z: z[:, _tensor(held, device)].clamp(min=MIN_RATE).log())]

    return _select(
        parts, encoders, {"": lambda x, k: x[_tensor(scored[k], device)]}, target,
        readout.fit_poisson, metrics.bits_per_spike, device, "bits_per_spike",
        also={"poisson_d2": metrics.poisson_d2}, own=own,
    )


def metric_of(target):
    """The score of a target. The standards do not set it, so a new score never changes the data."""
    if target.label:
        return "balanced_accuracy"
    return "poisson_d2" if target.events else "r2"


def _decoding(session, name, encoders, device):
    metric = metric_of(session.standard.targets[name])
    data = {k: session.target(name, k) for k in ("train", "val", "test")}
    parts = {k: (d.starts, session.counts(d.starts)) for k, d in data.items()}
    if metric == "balanced_accuracy":
        def pooled(bins):
            return lambda x, k: x.unflatten(1, (bins, -1)).mean(2).flatten(1)[_tensor(data[k].valid, device)]

        views = {f"parts={b}": pooled(b) for b in POOLS if session.standard.windows.bins % b == 0}
        target = {k: d.values[d.valid] for k, d in data.items()}
        return _select(parts, encoders, views, target, readout.fit_classes, metrics.balanced_accuracy, device, metric)
    views = {"": lambda x, k: x[_tensor(data[k].valid, device)]}
    target = {k: d.values[d.valid][:, None] for k, d in data.items()}
    fit, score = {
        "r2": (readout.fit_ridge, metrics.r2), "poisson_d2": (readout.fit_poisson, metrics.poisson_d2),
    }[metric]
    return _select(parts, encoders, views, target, fit, score, device, metric)


def _select(parts, encoders, views, target, fit, score, device, metric, also={}, own=None):
    """Try every encoder, view and penalty. Keep the one with the best validation score.

    ``also`` names more metrics to report for the kept readout. They never influence a choice.
    ``own`` replaces ``fit`` for an encoder that returns ``Rates``. Its penalty is None.
    """
    best = None
    for setting, encode in encoders.items():
        x = {k: encode(counts, starts) for k, (starts, counts) in parts.items()}
        rates = isinstance(x["train"], Rates)
        x = {k: _tensor(v.values if rates else v, device) for k, v in x.items()}
        for view_name, view in views.items():
            z = {k: view(v, k) for k, v in x.items()}
            for penalty, predict in (own if rates and own else fit)(z["train"], _tensor(target["train"], device)):
                value = score(predict(z["val"]).cpu().numpy(), target["val"])
                if np.isfinite(value) and (best is None or value > best["val"]):
                    test = predict(z["test"]).cpu().numpy()
                    best = {
                        "metric": metric, "val": value,
                        "test": score(test, target["test"]),
                        "also": {k: f(test, target["test"]) for k, f in also.items()},
                        "setting": " ".join(filter(None, (setting, view_name))), "penalty": penalty,
                        "samples": {k: len(v) for k, v in target.items()},
                    }
    if best is None:
        raise ValueError("No readout has a finite validation score")
    return best


def _tensor(x, device):
    return torch.as_tensor(x, device=device)
