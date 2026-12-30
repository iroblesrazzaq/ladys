"""FALCON M1 (muscle activity) and M2 (finger velocity), for decoding within one session.

Only the calibration file is used. The minival file is a copy of the start of the calibration
file, so it must not become validation data. Each channel is one unit. Its spikes are threshold
crossings and can come from more than one neuron.
"""

import h5py
import numpy as np
from torch_brain.data import ArrayDict, Data, Interval, IrregularTimeSeries, RegularTimeSeries

from nlb2.data._catalog import catalog

VERSION = 1

BIN_S = 0.02
# Group with the targets, suffix of the signal names, and the meaning of a timestamp. The FALCON
# decoders count M1 spikes in the 20 ms before a timestamp, and M2 spikes in the 20 ms after it.
FORMATS = {"falcon_m1": ("preprocessed_emg", "", "end"), "falcon_m2": ("finger_vel", "_vel", "start")}


def load(paths, keep=None):
    [path] = [p for p in paths if "held-in-calib" in p.name or "held-out-calib" in p.name]
    dataset, session_id = _identity(path)
    group, suffix, stamp = FORMATS[dataset]
    with h5py.File(path) as f:
        source = f["acquisition"][group]
        times = f["acquisition/eval_mask/timestamps"][:]
        first = float(times[0])
        if np.abs(times - first - np.arange(len(times)) * BIN_S).max() > 1e-4:
            raise ValueError(f"{path.name}: the timestamps are not on a 20 ms grid")
        signals, units_of = {}, []
        for name in sorted(source):
            if not np.array_equal(source[name]["timestamps"][:], times):
                raise ValueError(f"{path.name}: {name} has other timestamps than eval_mask")
            value = source[name]["data"][:].astype(np.float64).reshape(len(times))
            signals[name + suffix] = value
            units_of.append(str(source[name]["data"].attrs["unit"]))
        scored = f["acquisition/eval_mask/data"][:].astype(bool)
        start, end = f["intervals/trials/start_time"][:], f["intervals/trials/stop_time"][:]
        observed = np.unique(f["units/obs_intervals"][:], axis=0)
        channel = f["units/electrodes"][:]
        array = f["general/extracellular_ephys/electrodes/group_name"].asstr()[:]
        ids = f["units/id"][:].astype(str)
        count = np.diff(f["units/spike_times_index"][:].astype(np.int64), prepend=0)
        spikes, index = f["units/spike_times"][:], np.repeat(np.arange(len(count)), count)

    # A bin edge is a timestamp. A spike on an edge belongs to the later bin, also after rounding.
    origin = first - 5e-10 - (BIN_S if stamp == "end" else 0.0)

    def edge(sample):
        return origin + sample * BIN_S

    def snap(time):  # Splits are cut at trial edges, so these must lie on the grid too.
        return edge(np.round((time - origin) / BIN_S))

    runs = np.flatnonzero(np.diff(np.r_[False, scored, False].astype(int))).reshape(-1, 2)
    recording = Interval(observed[:, 0] - 1e-6, observed[:, 1] + 1e-6)
    domain = Interval(recording.start[0], recording.end[-1])
    active = count > 0  # A silent channel carries no input, and the contract needs a spike.
    units = ArrayDict(id=ids[active], probe_id=array[channel][active].astype(str))
    index = (np.cumsum(active) - 1)[index]
    data = Data(
        domain=domain,
        source=Data(
            dataset=dataset, session_id=session_id, subject_id=catalog(dataset).sessions[session_id].subject_id,
            connector_version=VERSION, clock="Zero is the start of the calibration file",
        ),
        recording=recording,
        probes=ArrayDict(id=np.unique(units.probe_id)),
        probe_invalid=Data(domain=recording),
        units=units,
        intervals=Data(
            domain=domain,
            trials=Interval(snap(start), snap(end), valid=np.ones(len(start), dtype=bool)),
            # The time that FALCON scores (eval_mask).
            evaluated=Interval(edge(runs[:, 0]), edge(runs[:, 1]), valid=np.ones(len(runs), dtype=bool)),
        ),
        signals=Data(domain=domain, **{
            name: RegularTimeSeries(
                sampling_rate=1 / BIN_S, domain_start=first,
                value=np.nan_to_num(value), valid=np.isfinite(value),
            ) for name, value in signals.items()
        }),
        signal_info=ArrayDict(
            name=np.array(list(signals)), unit=np.array(units_of), timestamp=np.array([stamp] * len(signals)),
        ),
    )
    if keep is not None:
        mask = keep(data)
        data.units = units.select_by_mask(mask)
        used = mask[index]
        spikes, index = spikes[used], (np.cumsum(mask) - 1)[index[used]]
    order = np.argsort(spikes, kind="stable")  # The source is not sorted.
    data.spikes = IrregularTimeSeries(timestamps=spikes[order], unit_index=index[order], domain=domain)
    return data


def _identity(path):
    """The files do not hold the catalog name of their session, but the catalog has their paths."""
    for dataset in FORMATS:
        for sid, session in catalog(dataset).sessions.items():
            if any(f.path.endswith(f"{path.parent.name}/{path.name}") for f in session.files):
                return dataset, sid
    raise ValueError(f"{path.name} is not a FALCON M1 or M2 file")
