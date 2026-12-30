"""Allen Visual Coding Neuropixels, from the AllenSDK NWB files."""

import h5py
import numpy as np
from torch_brain.data import ArrayDict, Data, Interval, IrregularTimeSeries

VERSION = 3

BLOCK_GAP_S = 20.0  # A longer pause between presentations starts a new block.
MAX_RUNNING_CM_S = 200.0  # Faster samples are wheel artifacts.
MOVIE_FPS = 30
PARAMETERS = (
    "orientation", "contrast", "temporal_frequency", "spatial_frequency", "phase", "size",
    "x_position", "y_position", "color", "Dir", "Speed", "frame",
)
UNIT_FIELDS = ("firing_rate", "isi_violations", "amplitude_cutoff", "presence_ratio", "snr")


def load(paths, keep=None):
    (path,) = paths
    with h5py.File(path) as f:
        x = f["units"]
        ends = x["spike_times_index"][:].astype(np.int64)
        starts = np.r_[0, ends[:-1]]
        electrodes = f["general/extracellular_ephys/electrodes"]
        channel = {c: i for i, c in enumerate(electrodes["id"][:])}
        row = np.array([channel[c] for c in x["peak_channel_id"][:]])
        probe_of_channel = electrodes["probe_id"][:].astype(str)
        units = ArrayDict(
            id=x["id"][:].astype(str), probe_id=probe_of_channel[row],
            quality=x["quality"].asstr()[:].astype(str), location=electrodes["location"].asstr()[:][row].astype(str),
            **{k: x[k][:] for k in UNIT_FIELDS},
        )

        spikes = x["spike_times"]
        used = np.flatnonzero(ends > starts)
        first = min(spikes[i] for i in starts[used])
        last = max(spikes[i] for i in ends[used] - 1)
        whole, probe_invalid = _invalid_times(f)
        recording = _remove(first, np.nextafter(last, np.inf), whole)
        domain = Interval(first, np.nextafter(last, np.inf))

        presentations = _presentations(f)
        signals, info = _signals(f, domain)
        data = Data(
            domain=domain,
            source=Data(
                dataset="allen_vcn", session_id=f["identifier"].asstr()[()],
                subject_id=f["general/subject/subject_id"].asstr()[()], connector_version=VERSION,
                clock="AllenSDK session clock; spikes, stimuli, running and eye video are synchronized to it",
            ),
            recording=recording,
            probes=ArrayDict(id=np.unique(probe_of_channel)),
            probe_invalid=Data(domain=domain, **probe_invalid),
            units=units,
            intervals=Data(domain=domain, presentations=presentations, blocks=_blocks(presentations)),
            signals=Data(domain=domain, **signals),
            signal_info=info,
        )
        chosen = np.arange(len(units))
        if keep is not None:
            mask = keep(data)
            chosen = np.flatnonzero(mask)
            data.units = units.select_by_mask(mask)
        # A file holds more than 100 million spikes, so read only the units in use.
        times = [spikes[starts[i]:ends[i]] for i in chosen]
    index = np.repeat(np.arange(len(times)), [len(t) for t in times])
    times = np.concatenate(times)
    order = np.argsort(times, kind="stable")
    data.spikes = IrregularTimeSeries(timestamps=times[order], unit_index=index[order], domain=domain)
    return data


def _invalid_times(f):
    """Return times that are invalid for the session, and times that are invalid for one probe."""
    whole, probe = [], {}
    if "intervals/invalid_times" in f:
        x = f["intervals/invalid_times"]
        tags, ends = x["tags"].asstr()[:], x["tags_index"][:].astype(int)
        for a, b, i, j in zip(x["start_time"][:], x["stop_time"][:], np.r_[0, ends[:-1]], ends):
            if "EcephysProbe" in tags[i:j]:
                probe.setdefault(tags[i:j][1], []).append((a, b))
            else:
                whole.append((a, b))
    # Independent probes can fail simultaneously. A sliceable Interval must be disjoint.
    return sorted(whole), {key: _merge(spans) for key, spans in probe.items()}


def _merge(spans):
    starts, ends = [], []
    for start, end in sorted(spans):
        if ends and start <= ends[-1]:
            ends[-1] = max(ends[-1], end)
        else:
            starts.append(start)
            ends.append(end)
    return Interval(np.asarray(starts), np.asarray(ends))


def _remove(first, last, holes):
    starts, ends = [first], []
    for a, b in holes:
        if b <= starts[-1] or a >= last:
            continue
        if a > starts[-1]:
            ends.append(a)
            starts.append(b)
        else:
            starts[-1] = b
    ends.append(last)
    if starts[-1] >= last:
        starts.pop()
        ends.pop()
    return Interval(np.array(starts), np.array(ends))


def _presentations(f):
    """Return every stimulus presentation. A movie has one row per frame."""
    start, end, name, condition, frame = [], [], [], [], []
    for key in f["intervals"]:
        if not key.endswith("_presentations") or key.startswith("spontaneous"):
            continue
        x = f["intervals"][key]
        n = len(x["id"])
        stimulus = key.removesuffix("_presentations")
        frames = np.full(n, np.nan)
        text = np.full(n, "", dtype=object)
        for p in PARAMETERS:
            if p not in x:
                continue
            values = x[p][:]
            if "movie" in stimulus:
                if p == "frame":
                    # One condition lasts one second, because single frames repeat too rarely.
                    frames = values.astype(float)
                    text = np.array([f"second={int(v) // MOVIE_FPS}" for v in frames], dtype=object)
                continue
            if p == "phase" and "gratings" in stimulus and stimulus != "static_gratings":
                continue  # A drifting grating stores the running frame count here.
            levels, code = np.unique(values.astype(str), return_inverse=True)
            if len(levels) > 1:
                text = text + np.array([f"{p}={v} " for v in levels], dtype=object)[code]
        start.append(x["start_time"][:])
        end.append(x["stop_time"][:])
        name.append(np.full(n, stimulus))
        condition.append(np.char.strip(text.astype(str)))
        frame.append(frames)
    start, end, name, condition, frame = map(np.concatenate, (start, end, name, condition, frame))
    order = np.argsort(start, kind="stable")
    start, end = start[order], end[order]
    # Frame times touch, and some overlap by a rounding error or one screen refresh.
    end = np.minimum(end, np.r_[start[1:], np.inf])
    return Interval(
        start, end, valid=end > start, stimulus=name[order], condition=condition[order], frame=frame[order],
    )


def _blocks(x):
    """Join consecutive presentations of one stimulus."""
    new = (x.stimulus[1:] != x.stimulus[:-1]) | (x.start[1:] - x.end[:-1] > BLOCK_GAP_S)
    first = np.r_[0, np.flatnonzero(new) + 1]
    last = np.r_[first[1:] - 1, len(x) - 1]
    return Interval(x.start[first], x.end[last], valid=np.ones(len(first), dtype=bool), stimulus=x.stimulus[first])


def _signals(f, domain):
    """Return running speed, and pupil area if the session has eye tracking."""
    signals, info = {}, []
    group = f["processing/running/running_speed"]
    speed = group["data"][:]
    # Each sample is the mean speed between its start and end, so it belongs to the center.
    stop = f["processing/running/running_speed_end_times"]["timestamps"][:]
    times = (group["timestamps"][:] + stop) / 2
    signals["running_speed"] = IrregularTimeSeries(
        times, value=speed, valid=np.isfinite(speed) & (np.abs(speed) <= MAX_RUNNING_CM_S), domain=domain,
    )
    info.append(("running_speed", "cm/s", "instant"))
    if "processing/filtered_gaze_mapping/pupil_area" in f:
        group = f["processing/filtered_gaze_mapping/pupil_area"]
        area = group["data"][:]
        signals["pupil_area"] = IrregularTimeSeries(
            group["timestamps"][:], value=area, valid=np.isfinite(area), domain=domain,
        )
        # Keep the label of the file, "Pixels ^ 2". Treat it as uncertain: typical values are near 0.002.
        info.append(("pupil_area", str(group["data"].attrs["unit"]), "instant"))
    names, units, stamps = map(np.array, zip(*info))
    return signals, ArrayDict(name=names, unit=units, timestamp=stamps)
