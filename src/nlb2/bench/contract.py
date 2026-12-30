"""The fields that every connector must supply, and one check that enforces them.

A connector returns a ``torch_brain.data.Data`` with these fields. All times are float
seconds on one session clock.

``source``      Data: dataset, session_id, subject_id, connector_version, clock (what time
                zero means).
``recording``   Interval: time in which the whole recording is valid.
``probes``      ArrayDict: id.
``probe_invalid`` Data with one disjoint Interval per affected probe, keyed by probe ID.
``units``       ArrayDict: id, probe_id and the quality values that unit filters use.
                ``firing_rate``, if present, is in spikes per second.
``spikes``      IrregularTimeSeries: timestamps (sorted) and unit_index (row in ``units``).
``intervals``   Data of named Intervals (trials, blocks, ...). Each has a boolean ``valid``.
``signals``     Data of named time series. Each has one-dimensional ``value`` and a boolean
                ``valid``. Use one signal for each component of a vector.
``signal_info`` ArrayDict: name, unit, timestamp. ``timestamp`` says if a sample is an
                ``instant``, or a bin labeled by its ``start`` or ``end``. Only a regular
                time series can hold bins.
``binned``      Optional Data, for units whose source gives counts but no spike times in some
                windows: unit_id, bin_s and windows (an Interval with ``counts``, shaped
                window, bin, unit). ``spikes`` has no event for these units in these windows.
"""

import numpy as np
from torch_brain.data import ArrayDict, Data, Interval, IrregularTimeSeries, RegularTimeSeries

FIELDS = {
    "source": Data, "recording": Interval, "probes": ArrayDict, "probe_invalid": Data,
    "units": ArrayDict, "spikes": IrregularTimeSeries, "intervals": Data, "signals": Data,
    "signal_info": ArrayDict,
}


class ContractError(ValueError):
    """A connector returned data that does not follow the contract."""


def check(data, *, unfiltered=False):
    """Raise ContractError that lists every broken rule. Return the data if all pass."""
    errors = []

    def need(ok, message):
        if not ok:
            errors.append(message)
        return ok

    for name, kind in FIELDS.items():
        need(name in data.keys() and isinstance(getattr(data, name), kind), f"{name}: needs a {kind.__name__}")
    if errors:
        raise ContractError("\n".join(errors))

    for key in ("dataset", "session_id", "subject_id", "connector_version", "clock"):
        need(str(getattr(data.source, key, "")).strip(), f"source.{key}: missing")

    def spans(name, x, disjoint):
        ok = len(x.start) == len(x.end) and np.isfinite(x.start).all() and np.isfinite(x.end).all()
        ok = need(ok, f"{name}: start and end must be finite")
        ok = ok and need((x.end > x.start).all(), f"{name}: every end must be after its start")
        if ok and disjoint:
            need((x.start[1:] >= x.end[:-1]).all(), f"{name}: must be sorted and must not overlap")

    if not need(len(data.recording) > 0, "recording: empty"):
        raise ContractError("\n".join(errors))
    spans("recording", data.recording, True)
    low, high = data.recording.start[0], data.recording.end[-1]

    def overlaps(name, start, end):
        """A wrong clock or a wrong time unit puts the times outside the recording."""
        need(((start <= high) & (end >= low)).all(), f"{name}: outside the recording. Check the clock and the time unit")

    probes, units = _ids(data.probes), _ids(data.units)
    need(len(probes) and len(set(probes)) == len(probes) and all(probes), "probes.id: must be unique and not empty")
    need(len(units) and len(set(units)) == len(units) and all(units), "units.id: must be unique and not empty")
    for probe in data.probe_invalid.keys():
        need(probe in probes, "probe_invalid: unknown probe")
        x = getattr(data.probe_invalid, probe)
        if need(isinstance(x, Interval), "probe_invalid: expected an Interval"):
            spans("probe_invalid", x, True)
            overlaps("probe_invalid", x.start, x.end)
    if need("probe_id" in data.units.keys(), "units.probe_id: missing"):
        need(set(_text(data.units.probe_id)) <= set(probes), "units.probe_id: unknown probe")

    t, index = data.spikes.timestamps, data.spikes.unit_index
    if need(len(t) and np.isfinite(t).all(), "spikes: empty or not finite"):
        need((np.diff(t) >= 0).all(), "spikes: must be sorted")
        known = need(np.issubdtype(index.dtype, np.integer), "spikes.unit_index: must be integers")
        known = known and need(index.min() >= 0 and index.max() < len(units), "spikes.unit_index: outside the units table")
        # Raw Allen recordings can include silent units before QC.
        if known and not unfiltered:
            need(np.all(np.bincount(index, minlength=len(units))), "spikes: some units have no spike")
        inside = ((t >= low) & (t <= high)).mean()  # Invalid time can cut the start or the end.
        need(inside > 0.9, "spikes: outside the recording. Check the clock and the time unit")
        need(t[-1] - t[0] > (high - low) / 2, "spikes: cover less than half of the recording. Check the time unit")
        if known and not unfiltered and "firing_rate" in data.units.keys():
            seconds = (data.recording.end - data.recording.start).sum()
            ratio = np.bincount(index, minlength=len(units)) / seconds / data.units.firing_rate
            # Not all units: a source can give a wrong rate to a few units, or use only the valid time of a probe.
            # A shifted or permuted unit_index agrees for about half of the units.
            share = ((ratio > 0.5) & (ratio < 2)).mean()
            need(share > 0.75, "spikes: do not agree with units.firing_rate. Check unit_index")

    if "binned" in data.keys():
        for message in _binned_errors(data, t, index):
            need(False, f"binned: {message}")

    for name in data.intervals.keys():
        x = getattr(data.intervals, name)
        if not isinstance(x, Interval):
            continue
        if need("valid" in x.keys() and x.valid.dtype == bool, f"intervals.{name}.valid: needs booleans"):
            spans(f"intervals.{name}", Interval(x.start[x.valid], x.end[x.valid]), True)
            overlaps(f"intervals.{name}", x.start[x.valid], x.end[x.valid])

    info = data.signal_info
    names = _text(info.name) if len(info) else []
    present = [k for k in data.signals.keys() if isinstance(getattr(data.signals, k), ArrayDict)]
    need(sorted(names) == sorted(present), "signal_info.name: must list every signal once")
    if len(info):
        need(all(_text(info.unit)), "signal_info.unit: missing")
        need(set(_text(info.timestamp)) <= {"instant", "start", "end"}, "signal_info.timestamp: unknown value")
        for name, stamp in zip(names, _text(info.timestamp)):
            regular = isinstance(getattr(data.signals, name, None), RegularTimeSeries)
            need(stamp == "instant" or regular, f"signals.{name}: only a regular time series can hold bins")
    for name in present:
        x = getattr(data.signals, name)
        if not need(isinstance(x, (IrregularTimeSeries, RegularTimeSeries)), f"signals.{name}: needs a time series"):
            continue
        if not need({"value", "valid"} <= set(x.keys()) and x.valid.dtype == bool, f"signals.{name}: needs value and valid"):
            continue
        if not need(x.value.ndim == 1 and x.valid.shape == x.value.shape, f"signals.{name}: value and valid must be one-dimensional"):
            continue
        need(np.isfinite(x.value[x.valid]).all(), f"signals.{name}: a valid sample is not finite")
        overlaps(f"signals.{name}", x.timestamps[:1], x.timestamps[-1:])
        need((np.diff(x.timestamps) > 0).all(), f"signals.{name}: timestamps must increase")

    if errors:
        raise ContractError(f"{data.source.dataset} {data.source.session_id}\n" + "\n".join(errors))
    return data


def _binned_errors(data, times, index):
    x = data.binned
    if not isinstance(x, Data) or not {"windows", "unit_id", "bin_s"} <= set(x.keys()):
        return ["needs windows, unit_id and bin_s"]
    w = x.windows
    if not isinstance(w, Interval) or "counts" not in w.keys() or not len(w):
        return ["windows must be an Interval with counts"]
    if w.counts.ndim != 3 or w.counts.shape[2] != len(x.unit_id) or len(set(_text(x.unit_id))) != len(x.unit_id):
        return ["counts must have the shape (window, bin, unit), with one unique unit_id for each unit"]
    if not np.issubdtype(w.counts.dtype, np.integer) or w.counts.min() < 0:
        return ["counts must be integers and not negative"]
    if not (w.start[1:] >= w.end[:-1]).all():
        return ["windows must be sorted and must not overlap"]
    if not np.allclose(w.end - w.start, w.counts.shape[1] * x.bin_s, rtol=0, atol=1e-6):
        return ["the bins must fill each window"]
    # A spike here would be an invented time, or would count twice.
    event = times[np.isin(np.asarray(_text(data.units.id))[index], _text(x.unit_id))]
    if (np.searchsorted(event, w.end - 1e-6) > np.searchsorted(event, w.start + 1e-6)).any():
        return ["a unit has both spike times and binned counts in a window"]
    return []


def _text(values):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def _ids(table):
    return _text(table.id) if "id" in table.keys() else []
