"""Score a frozen representation: fit readouts on train, choose on validation, score on test.

A representation is a function ``encode(counts, starts)``. ``counts`` is a (window, bin, unit)
array with only the units that the model may see, and ``starts`` holds the window start times.
It returns (window, bin, feature). For co-smoothing, held-out units never reach ``encode``.
"""

import numpy as np
import torch

from . import metrics, readout

POOLS = (1, 5)  # A label readout sees the window mean, or the means of five equal parts.


def evaluate(session, encoders, device="cpu"):
    """Return {target: scores}. ``encoders`` maps a setting name to an ``encode`` function.

    The setting and the penalty with the best validation score win, separately for each
    target. Test scores never influence a choice.
    """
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
    return _select(
        parts, encoders, {"": lambda x, k: x[_tensor(scored[k], device)]}, target,
        readout.fit_poisson, metrics.bits_per_spike, device, "bits_per_spike",
        also={"poisson_d2": metrics.poisson_d2},
    )


def _decoding(session, name, encoders, device):
    metric = session.standard.targets[name].metric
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


def _select(parts, encoders, views, target, fit, score, device, metric, also={}):
    """Try every encoder, view and penalty. Keep the one with the best validation score.

    ``also`` names more metrics to report for the kept readout. They never influence a choice.
    """
    best = None
    for setting, encode in encoders.items():
        x = {k: _tensor(encode(counts, starts), device) for k, (starts, counts) in parts.items()}
        for view_name, view in views.items():
            z = {k: view(v, k) for k, v in x.items()}
            for penalty, predict in fit(z["train"], _tensor(target["train"], device)):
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
