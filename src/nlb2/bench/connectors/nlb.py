"""Neural Latents Benchmark 2021, with its published trial split and held-out units.

A dataset has a training file and a test file with separate clocks. Here the test file starts
``PAUSE_S`` after the training file. The test file has no held-out units. NLB publishes them
only as counts in 5 ms bins, so they stay counts (``data.binned``) and get no spike times.
"""

import hashlib
import os
from pathlib import Path
from urllib.request import urlretrieve

import h5py
import numpy as np
from torch_brain.data import ArrayDict, Data, Interval, IrregularTimeSeries

from nlb2.data._catalog import catalog

VERSION = 3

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
        heldin = np.flatnonzero(~units.heldout)
        if not np.array_equal(b["units/id"][:].astype(str), units.id[heldin]):
            raise ValueError(f"{name}: the test file has other held-in units than the training file")
    start, end, split, onset = map(np.concatenate, (start, end, split, onset))
    counts = _heldout_test_counts(name, train.parents[2], int((split == "test").sum()), int(units.heldout.sum()))

    # A spike on a bin edge belongs to the later bin. nlb_tools rounds times to 1 ns for this.
    used = split != "none"  # Unused trials can have no event time.
    first = onset[used] - 5e-10
    recording = Interval(observed[:, 0] - 1e-6, observed[:, 1] + 1e-6)
    domain = Interval(recording.start[0], recording.end[-1])
    windows = Interval(first, _close(first, first + (after - before)), valid=np.isfinite(first), split=split[used])
    test_window = windows.split == "test"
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
        signals=Data(domain=domain),
        signal_info=ArrayDict(name=np.empty(0, dtype=str), unit=np.empty(0, dtype=str), timestamp=np.empty(0, dtype=str)),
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


def _heldout_test_counts(name, folder, trials, units):
    """Return the counts of the held-out units in the test trials, as (trial, bin, unit)."""
    with h5py.File(_targets(folder)) as f:
        published = f[name]["eval_spikes_heldout"][:]
    counts = published.astype(np.int64)
    if (len(counts), counts.shape[2]) != (trials, units) or not np.array_equal(counts, published):
        raise ValueError(f"{name}: the published test counts do not fit the test trials")
    return counts


def _targets(folder):
    """Download the published test counts once, and verify them at each load."""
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
