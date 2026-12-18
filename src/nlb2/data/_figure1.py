"""Figure 1 split prototype. Reference: jonathanhuml/nlb2@5f12d67, figure1_data.py."""

import hashlib
from pathlib import Path

import h5py
import numpy as np

DT = 0.02
CENTERS = (np.arange(50) + 0.5) * DT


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


def _wheel(recording):
    wheel = recording["wheel"]
    speed = wheel["wheel_speed"][:]
    rate = float(wheel.attrs["sampling_rate"])
    return float(wheel["domain/start"][0]) + np.arange(len(speed)) / rate, speed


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
    times, speed = _wheel(recording)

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
            values = np.interp(start + CENTERS, times, speed, left=np.nan, right=np.nan)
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


def save_figure1_splits(source, destination):
    """Save the session ID, window indices and unit mask, without copying recordings."""
    with h5py.File(source, "r") as f:
        splits, mask = figure1_splits(f)
    np.savez(destination, eid=Path(source).stem, heldout=mask, **splits)


def load_figure1(source, split_file):
    """Prepare one session in RAM for the Figure 1 training loop."""
    eid = Path(source).stem
    with np.load(split_file) as saved, h5py.File(source, "r") as f:
        if saved["eid"].item() != eid:
            raise ValueError("Split belongs to another recording")
        mask = saved["heldout"]
        heldin = np.flatnonzero(~mask)
        unit_map = np.full(len(mask), -1, dtype=np.int64)
        unit_map[heldin] = np.arange(len(heldin))
        times = f["spikes/timestamps"][:]
        units = f["spikes/unit_index"][:]
        if np.any(times[1:] < times[:-1]):
            raise ValueError("Spikes must be sorted")
        windows = f["task_aligned_intervals/movement_window"]
        wheel_times, speed = _wheel(f)
        starts_all = windows["start"][:]
        trials = windows["trial_index"][:]
        splits = {}
        for name in ("train", "val", "test"):
            rows = saved[name]
            starts = starts_all[rows]
            counts = np.zeros((len(rows), len(CENTERS), len(mask)), dtype=np.float32)
            behavior = np.empty(counts.shape[:2], dtype=np.float32)
            spike_times, spike_units = [], []
            for i, start in enumerate(starts):
                a = float(start)
                lo, hi = np.searchsorted(times, [a, a + 1])
                t, u = times[lo:hi] - a, units[lo:hi]
                np.add.at(counts[i], (np.floor(t / DT).astype(int), u), 1)
                behavior[i] = np.interp(a + CENTERS, wheel_times, speed)
                # MtM sees only held-in events, with contiguous unit indices.
                idx = unit_map[u]
                keep = idx >= 0
                spike_times.append(t[keep].astype(np.float32))
                spike_units.append(idx[keep])
            splits[name] = dict(
                counts=counts, behavior=behavior, spike_times=spike_times,
                spike_units=spike_units, starts=starts, trial_ids=trials[rows],
            )
        return dict(
            eid=eid, subject=str(f["subject"].attrs["id"]), dt=DT, splits=splits,
            heldin=heldin, heldout=np.flatnonzero(mask), unit_ids=f["units/id"].asstr()[:],
            regions=f["units/region_beryl"].asstr()[:], cosmos=f["units/region_cosmos"].asstr()[:],
            xyz=f["units/location"][:],
        )
