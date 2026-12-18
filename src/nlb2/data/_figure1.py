"""Figure 1 split prototype. Reference: jonathanhuml/nlb2@5f12d67, figure1_data.py."""

import hashlib

import numpy as np


def _heldout(ids, regions):
    """Keep singletons as inputs and hold out about 20% of each other region."""
    mask = np.zeros(len(ids), dtype=bool)
    for region in np.unique(regions):
        members = np.flatnonzero(regions == region)
        if len(members) < 2:
            continue
        ranked = sorted(
            members,
            key=lambda i: hashlib.sha256(f"figure1-mask-v1/{ids[i]}".encode()).digest(),
        )
        mask[ranked[:max(1, round(0.2 * len(members)))]] = True
    if mask.sum() < 2:
        raise ValueError("Insufficient held-out units")
    return mask


def figure1_splits(recording):
    """Return movement-window row indices and a held-out unit mask for one open IBL H5."""
    if recording["brainset"].attrs["unit_filtering"] != "selected_units":
        raise ValueError("Expected quality-filtered data")
    mask = _heldout(
        recording["units/id"].asstr()[:], recording["units/region_beryl"].asstr()[:]
    )
    windows = recording["task_aligned_intervals/movement_window"]
    starts, ends = windows["start"][:], windows["end"][:]
    trials = windows["trial_index"][:]
    wheel = recording["wheel"]
    speed = wheel["wheel_speed"][:]
    times = float(wheel["domain/start"][0]) + np.arange(len(speed)) / float(wheel.attrs["sampling_rate"])
    centers = (np.arange(50) + 0.5) * 0.02

    splits = {}
    seen = set()
    previous_end = -np.inf
    for name in ("train", "val", "test"):
        domain = recording[f"ts1_{name}_domain"]
        lo, hi = domain["start"][:], domain["end"][:]
        eligible = ((starts[:, None] >= lo) & (ends[:, None] <= hi)).any(axis=1)
        kept = []
        last_end = -np.inf
        for i in np.flatnonzero(eligible):
            start = float(starts[i])
            if start < last_end or start + 1 > float(ends[i]) + 1e-6:
                continue
            # Both tasks use only windows with valid wheel speed at all 50 bin centers.
            values = np.interp(start + centers, times, speed, left=np.nan, right=np.nan)
            if not np.isfinite(values).all():
                continue
            kept.append(i)
            last_end = start + 1
        if len(kept) < 20:
            raise ValueError(f"{name}: only {len(kept)} valid windows")
        if starts[kept[0]] <= previous_end or not seen.isdisjoint(trials[kept]):
            raise ValueError(f"Overlapping times or trials in {name}")
        seen.update(trials[kept])
        previous_end = last_end
        splits[name] = np.asarray(kept)
    return splits, mask
