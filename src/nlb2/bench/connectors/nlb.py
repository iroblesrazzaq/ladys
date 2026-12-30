"""Neural Latents Benchmark 2021, with its published trial split and held-out units.

A dataset has a training file and a test file with separate clocks. Here the test file starts
``PAUSE_S`` after the training file. The test file has no held-out units. NLB publishes them
only as counts in 5 ms bins, so they stay counts (``data.binned``) and get no spike times.

Hand or finger velocity has one 200 Hz signal per direction. The training part is resampled as
in nlb_tools. The test file has no behavior, so the test part is the published evaluation data.
It exists only at ``LAG_S`` after each bin of a test window. Numbers keep the published unit.
"""

import hashlib
import os
from pathlib import Path
from urllib.request import urlretrieve

import h5py
import numpy as np
from scipy.signal import decimate
from torch_brain.data import ArrayDict, Data, Interval, IrregularTimeSeries, RegularTimeSeries

from nlb2.data._catalog import catalog

VERSION = 4

TARGETS_URL = "https://media.githubusercontent.com/media/neurallatents/nlb_tools/main/data/eval_data_test.h5"
TARGETS_SHA256 = "f2f434d30193251b58e6a693381fdd185c8fbc0e47d38f8810e65295bc42c865"
PAUSE_S = 20.0
BIN_S = 0.005
# Published windows: event, start and end relative to the event. In dmfc_rsg the length of the
# scored window differs between trials, so it is not supported yet.
MAZE = ("move_onset_time", -0.25, 0.45)
WINDOWS = {
    "mc_maze": MAZE, "mc_maze_large": MAZE, "mc_maze_medium": MAZE, "mc_maze_small": MAZE,
    "mc_rtt": ("start_time", 0.0, 0.6), "area2_bump": ("move_onset_time", -0.1, 0.5),
}
# Published time from a spike bin to the velocity that it predicts.
LAG_S = {
    "mc_maze": 0.1, "mc_maze_large": 0.12, "mc_maze_medium": 0.12, "mc_maze_small": 0.12,
    "mc_rtt": 0.14, "area2_bump": -0.02,
}


def load(paths, keep=None):
    test, train = sorted(paths)  # desc-test, desc-train
    name = _dataset(train)
    event, before, after = WINDOWS[name]
    with h5py.File(train) as a, h5py.File(test) as b:
        x = a["units"]
        rows = a["general/extracellular_ephys/electrodes/group_name"].asstr()[:]
        row = x["electrodes"][:]
        if name.startswith("mc_maze"):
            # The files point every unit to the first array. The unit ID is 1xxx or 2xxx, and the
            # electrode table lists PMd, then M1, with 96 rows each. We read 1 as PMd and 2 as M1.
            row = row + 96 * (x["id"][:] // 1000 - 1)
        units = ArrayDict(
            id=x["id"][:].astype(str), probe_id=rows[row].astype(str),
            heldout=x["heldout"][:].astype(bool),
        )
        shift = np.ceil(_end(a) + PAUSE_S)
        subject = a["general/subject/subject_id"].asstr()[()]
        start, end, split, onset = [], [], [], []
        for f, offset in ((a, 0.0), (b, shift)):
            trials = f["intervals/trials"]
            start.append(trials["start_time"][:] + offset)
            end.append(trials["stop_time"][:] + offset)
            split.append(trials["split"].asstr()[:].astype(str))
            onset.append(_grid(trials[event][:] + before) + offset)
        observed = np.concatenate([_observed(a), _observed(b) + shift])
        (times, index), (more, row) = _spikes(a), _spikes(b)
        behavior, velocity, unit = _velocity(a)
        bump = a["intervals/trials/ctr_hold_bump"][:] == 1 if name == "area2_bump" else None
        heldin = np.flatnonzero(~units.heldout)
        if not np.array_equal(b["units/id"][:].astype(str), units.id[heldin]):
            raise ValueError(f"{name}: the test file has other held-in units than the training file")
    start, end, split, onset = map(np.concatenate, (start, end, split, onset))
    tests = int((split == "test").sum())
    counts, published, test_bump = _test_targets(name, train.parents[2], tests, int(units.heldout.sum()))
    velocity = _add_test_velocity(velocity, published, onset[split == "test"] + LAG_S[name])

    # A spike on a bin edge belongs to the later bin. nlb_tools rounds times to 1 ns for this.
    used = split != "none"  # Unused trials can have no event time.
    first = onset[used] - 5e-10
    recording = Interval(observed[:, 0] - 1e-6, observed[:, 1] + 1e-6)
    domain = Interval(recording.start[0], recording.end[-1])
    windows = Interval(first, _close(first, first + (after - before)), valid=np.isfinite(first), split=split[used])
    if bump is not None:  # NLB fits one decoder for active trials and one for passive trials.
        windows.passive = np.concatenate([bump, test_bump])[used]
    test_window = windows.split == "test"
    signals = {f"{behavior}_{axis}": value for axis, value in zip("xy", velocity.T, strict=True)}
    data = Data(
        domain=domain,
        source=Data(
            dataset="nlb", session_id=name, subject_id=subject, connector_version=VERSION,
            clock=f"Zero is the start of the training file; the test file starts at {shift:g} s",
        ),
        recording=recording,
        probes=ArrayDict(id=np.unique(units.probe_id)),
        probe_invalid=Data(domain=recording),
        units=units,
        intervals=Data(
            domain=domain,
            trials=Interval(start, _close(start, end), valid=used, split=split),
            windows=windows,
        ),
        signals=Data(domain=domain, **{
            key: RegularTimeSeries(
                sampling_rate=1 / BIN_S, domain_start=0.0,
                value=np.nan_to_num(value), valid=np.isfinite(value),
            ) for key, value in signals.items()
        }),
        signal_info=ArrayDict(
            name=np.array(list(signals)), unit=np.array([unit] * len(signals)),
            timestamp=np.array(["instant"] * len(signals)),
        ),
        binned=Data(
            domain=domain, unit_id=units.id[units.heldout], bin_s=BIN_S,
            windows=Interval(windows.start[test_window], windows.end[test_window], counts=counts),
        ),
    )
    times = np.concatenate([times, more + shift])
    index = np.concatenate([index, heldin[row]])
    if keep is not None:
        mask = keep(data)
        data.units = units.select_by_mask(mask)
        used = mask[index]
        times, index = times[used], (np.cumsum(mask) - 1)[index[used]]
    order = np.argsort(times, kind="stable")
    data.spikes = IrregularTimeSeries(timestamps=times[order], unit_index=index[order], domain=domain)
    return data


def _dataset(path):
    """The files do not hold the name of their dataset, but the catalog has their paths."""
    for sid in WINDOWS:
        if any(f.path.endswith(f"{path.parent.name}/{path.name}") for f in catalog("nlb").files([sid])):
            return sid
    raise ValueError(f"{path.name} is not a supported NLB dataset. Choose from {sorted(WINDOWS)}")


def _end(f):
    return float(max(f["intervals/trials/stop_time"][-1], f["units/obs_intervals"][:, 1].max()))


def _observed(f):
    """The time in which spikes were recorded. All units of a file have the same intervals."""
    return np.unique(f["units/obs_intervals"][:], axis=0)


def _grid(times):
    """nlb_tools bins the whole file first, so a window starts at the next 5 ms edge."""
    return np.ceil(np.round(times / BIN_S, 6)) * BIN_S


def _close(start, end):
    """Adjacent trials in mc_rtt overlap by a rounding error. Remove only that error."""
    end = end.copy()
    rounding = (end[:-1] > start[1:]) & (end[:-1] - start[1:] < 1e-6)
    end[:-1][rounding] = start[1:][rounding]
    return end


def _spikes(f):
    counts = np.diff(f["units/spike_times_index"][:].astype(np.int64), prepend=0)
    return f["units/spike_times"][:], np.repeat(np.arange(len(counts)), counts)


def _velocity(f):
    """Return the name, the velocity at 200 Hz from time zero as (sample, direction), and its unit.

    These are the steps of ``NWBDataset.resample`` in nlb_tools: fill gaps, filter, take every
    fifth sample, then remove the samples in the gaps again.
    """
    group = f["processing/behavior"]
    name = "finger_vel" if "finger_vel" in group else "hand_vel"
    source = group[name]
    unit = {0.001: "mm/s", 0.01: "cm/s"}[round(float(source["data"].attrs["conversion"]), 6)]
    if "timestamps" in source:
        times = source["timestamps"][:]
    else:
        clock = source["starting_time"]
        times = clock[()] + np.arange(len(source["data"])) / clock.attrs["rate"]
    row = np.round(times * 1000).astype(np.int64)
    if np.abs(times * 1000 - row).max() > 1e-3:
        raise ValueError(f"{name}: the samples are not on a 1 ms grid")
    raw = np.full((max(round(_end(f) * 1000), row[-1] + 1), 2), np.nan)
    raw[row] = source["data"][:]
    clock, step = np.arange(len(raw)), round(BIN_S * 1000)
    out = []
    for value in raw.T:
        good = np.isfinite(value)
        smooth = decimate(np.interp(clock, clock[good], value[good]), step, n=500, ftype="fir")
        out.append(np.where(good[::step], smooth, np.nan))
    return name, np.stack(out, axis=1), unit


def _add_test_velocity(train, published, starts):
    """Put the published values of each test window on the 200 Hz grid. The rest stays NaN."""
    rows = np.round(starts / BIN_S).astype(np.int64)[:, None] + np.arange(published.shape[1])
    if rows.min() < len(train):
        raise ValueError("Test behavior starts before the end of the training file")
    out = np.full((rows.max() + 1, 2), np.nan)
    out[:len(train)] = train
    out[rows] = published
    return out


def _test_targets(name, folder, trials, units):
    """Return the held-out counts, the velocity and the passive trials (or None) of the test trials."""
    with h5py.File(_targets(folder)) as f:
        published = f[name]["eval_spikes_heldout"][:]
        velocity = f[name]["eval_behavior"][:].astype(np.float64)
        passive = f[name]["eval_decode_mask"][:, 1].astype(bool) if name == "area2_bump" else None
    counts = published.astype(np.int64)
    if (len(counts), counts.shape[2]) != (trials, units) or not np.array_equal(counts, published):
        raise ValueError(f"{name}: the published test counts do not fit the test trials")
    if velocity.shape != (*counts.shape[:2], 2):
        raise ValueError(f"{name}: the published test velocity does not fit the test counts")
    return counts, velocity, passive


def _targets(folder):
    """Download the published test targets once, and verify them at each load."""
    path = Path(folder) / "eval_data_test.h5"
    if not path.is_file():
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        try:
            urlretrieve(TARGETS_URL, part)
            _verify(part, f"The download from {TARGETS_URL}")
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)
    _verify(path, f"{path} is damaged. Delete it and run again. It")
    return path


def _verify(path, text):
    if hashlib.sha256(path.read_bytes()).hexdigest() != TARGETS_SHA256:
        raise ValueError(f"{text} does not have the published checksum")
