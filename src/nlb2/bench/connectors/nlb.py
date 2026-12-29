"""Neural Latents Benchmark 2021, with its published trial split and held-out units.

A dataset has a training file and a test file with separate clocks. Here the test file starts
``PAUSE_S`` after the training file. The test file has no held-out units. NLB publishes them
as counts in 5 ms bins, so each of those spikes is placed at the center of its bin.
"""

import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlretrieve

import h5py
import numpy as np
from torch_brain.data import ArrayDict, Data, Interval, IrregularTimeSeries

from nlb2.data._catalog import catalog

VERSION = 1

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
        units = ArrayDict(
            id=x["id"][:].astype(str), probe_id=rows[x["electrodes"][:]].astype(str),
            heldout=x["heldout"][:].astype(bool),
        )
        length, test_length = (_end(f) for f in (a, b))
        shift = np.ceil(length + PAUSE_S)
        subject = a["general/subject/subject_id"].asstr()[()]
        start, end, split, onset = [], [], [], []
        for f, offset in ((a, 0.0), (b, shift)):
            trials = f["intervals/trials"]
            start.append(trials["start_time"][:] + offset)
            end.append(trials["stop_time"][:] + offset)
            split.append(trials["split"].asstr()[:].astype(str))
            onset.append(_grid(trials[event][:] + before) + offset)
        (times, index), (more, row) = _spikes(a), _spikes(b)
        heldin = np.flatnonzero(~units.heldout)
        if not np.array_equal(b["units/id"][:].astype(str), units.id[heldin]):
            raise ValueError(f"{name}: the test file has other held-in units than the training file")
    start, end, split, onset = map(np.concatenate, (start, end, split, onset))
    extra, unit = _heldout_test_spikes(name, train.parents[2], onset[split == "test"], np.flatnonzero(units.heldout))

    # A spike on a bin edge belongs to the later bin. nlb_tools rounds times to 1 ns for this.
    used = split != "none"  # Unused trials can have no event time.
    first = onset[used] - 5e-10
    recording = Interval(np.array([-1e-6, shift - 1e-6]), np.array([length, shift + test_length]))
    domain = Interval(recording.start[0], recording.end[-1])
    data = Data(
        domain=domain,
        source=Data(
            dataset="nlb", session_id=name, subject_id=subject, connector_version=VERSION,
            clock=f"Zero is the start of the training file; the test file starts at {shift:g} s",
        ),
        recording=recording,
        probes=ArrayDict(id=np.unique(units.probe_id)),
        probe_invalid=Interval(np.empty(0), np.empty(0), probe_id=np.empty(0, dtype=str)),
        units=units,
        intervals=Data(
            domain=domain,
            trials=Interval(start, _close(start, end), valid=used, split=split),
            windows=Interval(first, _close(first, first + (after - before)), valid=np.isfinite(first), split=split[used]),
        ),
        signals=Data(domain=domain),
        signal_info=ArrayDict(name=np.empty(0, dtype=str), unit=np.empty(0, dtype=str), timestamp=np.empty(0, dtype=str)),
    )
    times = np.concatenate([times, more + shift, extra])
    index = np.concatenate([index, heldin[row], unit])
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


def _heldout_test_spikes(name, folder, starts, units):
    """Return times and unit rows of the held-out spikes of the test trials."""
    with h5py.File(_targets(folder)) as f:
        counts = f[name]["eval_spikes_heldout"][:].astype(int)
    if (len(counts), counts.shape[2]) != (len(starts), len(units)):
        raise ValueError(f"{name}: the published test counts do not fit the test trials")
    trial, step, unit = np.nonzero(counts)
    repeat = counts[trial, step, unit]
    return np.repeat(starts[trial] + (step + 0.5) * BIN_S, repeat), np.repeat(units[unit], repeat)


def _targets(folder):
    """Download the published test counts once, and verify them at each load."""
    path = Path(folder) / "eval_data_test.h5"
    if not path.is_file():
        handle, part = tempfile.mkstemp(dir=folder, suffix=".part")
        os.close(handle)
        try:
            urlretrieve(TARGETS_URL, part)
            os.replace(part, path)
        finally:
            Path(part).unlink(missing_ok=True)
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != TARGETS_SHA256:
        raise ValueError(f"{path} does not have the published checksum")
    return path
