"""Reference representations. Each function returns {setting: encode} for ``evaluate``."""

import numpy as np
import torch

SIGMAS_MS = (10, 20, 50, 100, 200, 400)
LAGS_MS = (0, 60)  # Visual cortex responds about 60 ms after the screen changes.


def smoothing(session, device="cpu"):
    """Spike counts, smoothed with a Gaussian inside each window."""
    w = session.standard.windows

    def encoder(sigma_ms):
        t = torch.arange(w.bins, dtype=torch.float32, device=device) * w.bin_ms
        kernel = torch.exp(-((t[:, None] - t) ** 2) / (2 * sigma_ms**2))
        kernel /= kernel.sum(1, keepdim=True)  # The kernel is cut at the window edges.
        return lambda counts, starts: torch.einsum("ts,wsu->wtu", kernel, torch.as_tensor(counts, device=device))

    return {f"sigma={s}ms": encoder(s) for s in SIGMAS_MS}


def stimulus(session, device="cpu"):
    """The identity of the stimulus on the screen. This baseline uses no neural data."""
    if "presentations" not in session.data.intervals.keys():
        raise ValueError(f"{session.data.source.dataset} has no stimulus presentations")
    shown, w = session.data.intervals.presentations, session.standard.windows
    names, name = np.unique(shown.stimulus, return_inverse=True)
    labels = np.char.add(np.char.add(shown.stimulus, "/"), shown.condition)
    conditions, condition = np.unique(labels, return_inverse=True)

    def encoder(lag_ms):
        def encode(counts, starts):
            t = starts[:, None] + (np.arange(w.bins) + 0.5) * w.dt - lag_ms / 1000
            i = np.maximum(np.searchsorted(shown.start, t, side="right") - 1, 0)
            on = (shown.start[i] <= t) & (t < shown.end[i]) & shown.valid[i]
            out = np.zeros((*t.shape, len(names) + len(conditions)), dtype=np.float32)
            window, b = np.nonzero(on)
            out[window, b, name[i[on]]] = 1
            out[window, b, len(names) + condition[i[on]]] = 1
            return out

        return encode

    return {f"lag={lag}ms": encoder(lag) for lag in LAGS_MS}


BASELINES = {"smoothing": smoothing, "stimulus": stimulus}
