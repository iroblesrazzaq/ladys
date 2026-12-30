"""Apply a standard to one session: units, splits, neuron mask, windows and targets."""

import operator
from dataclasses import dataclass

import numpy as np

from nlb2.data import splits as rules

from .connectors import load_session
from .standard import FILTER, Standard

OPERATORS = {"==": operator.eq, ">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt}
MAX_SAMPLE_GAP_S = 0.1  # Do not interpolate a signal across a longer gap.
SAME_TIME_S = 1e-6


@dataclass(frozen=True)
class TargetData:
    """Windows of one target in one split. ``valid`` marks the values to fit and score."""

    starts: np.ndarray  # (window,)
    values: np.ndarray  # (window, bin) for a signal, (window,) for a label
    valid: np.ndarray  # Same shape as values


class BinnedCounts:
    """Counts that the source gives without spike times (``data.binned`` in the contract)."""

    def __init__(self, data, windows):
        self.counts = None
        if "binned" not in data.keys():
            return
        x, self.w = data.binned, windows
        row = {str(u): i for i, u in enumerate(data.units.id)}
        kept = np.array([str(u) in row for u in x.unit_id], dtype=bool)
        if not kept.any():
            return
        self.rows = np.array([row[str(u)] for u in x.unit_id[kept]])
        self.start, self.end, self.bin_s = x.windows.start, x.windows.end, float(x.bin_s)
        self.counts = x.windows.counts[:, :, kept]

    def fill(self, out, starts):
        """Write the counts into ``out`` (window, bin, unit) and return it."""
        if self.counts is None:
            return out
        starts = np.asarray(starts)
        i = np.minimum(np.searchsorted(self.start, starts - SAME_TIME_S), len(self.start) - 1)
        same = np.abs(self.start[i] - starts) < SAME_TIME_S
        j = np.searchsorted(self.end, starts + SAME_TIME_S)
        touch = np.r_[self.start, np.inf][j] < starts + self.w.length_s - SAME_TIME_S
        fits = self.counts.shape[1] == self.w.bins and np.isclose(self.bin_s, self.w.dt)
        if (touch & ~(same & fits)).any():
            raise ValueError("Some units have only binned counts here. Use the published windows and bin width")
        for window, k in zip(np.flatnonzero(same), i[same]):
            out[window][:, self.rows] = self.counts[k]
        return out


@dataclass(frozen=True)
class Session:
    data: object
    standard: Standard
    splits: dict  # {"train", "val", "test"}: (n, 2) seconds
    windows: dict  # {"train", "val", "test"}: (starts, scored mask). Each bin is scored once.
    heldout: np.ndarray  # Boolean mask over units. All False for decoding.

    def counts(self, starts):
        """Spike counts as (window, bin, unit) for windows that start at ``starts``."""
        w = self.standard.windows
        times, units = self.data.spikes.timestamps, self.data.spikes.unit_index
        out = np.zeros((len(starts), w.bins, len(self.data.units)), dtype=np.float32)
        first = np.searchsorted(times, starts)
        last = np.searchsorted(times, starts + w.length_s)
        for i, (a, b) in enumerate(zip(first, last)):
            bins = np.minimum(((times[a:b] - starts[i]) / w.dt).astype(int), w.bins - 1)
            np.add.at(out[i], (bins, units[a:b]), 1)
        return BinnedCounts(self.data, w).fill(out, starts)

    def missing(self, name):
        """True if this session has no such signal and the standard allows that."""
        target = self.standard.targets[name]
        absent = target.signal is not None and target.signal not in self.data.signals.keys()
        if absent and target.required:
            raise ValueError(f"{self.data.source.session_id} has no signal {target.signal!r}")
        return absent

    def target(self, name, split):
        """Return the windows and values of one target in one split."""
        target, w = self.standard.targets[name], self.standard.windows
        if target.align is None:
            starts, valid = self.windows[split]
        else:
            table, event = target.align.split(".")
            table = _intervals(self.data, table)
            starts = _field(table, event) + target.offset_s
            use = table.valid & np.isfinite(starts)
            use[use] = _inside(starts[use], w.length_s, self.splits[split])
            starts, valid = starts[use], np.ones((use.sum(), w.bins), dtype=bool)
        if target.label:
            labels = _field(table, target.label.split(".")[1])[use]
            return TargetData(starts, labels, np.isfinite(labels))
        read = _events if target.events else _sample
        info = self.data.signal_info
        stamp = str(info.timestamp[list(info.name).index(target.signal)])
        signal = getattr(self.data.signals, target.signal)
        values, good = read(signal, stamp, starts + (target.lag_s or 0.0), w.bins, w.dt)
        valid = valid & good
        some = valid.any(axis=1)
        return TargetData(starts[some], values[some], valid[some])


def prepare(standard, session_id=None, *, data=None, cache=None):
    """Load one session (or take ``data`` that follows the contract) and apply a standard."""
    if data is None:
        data = load_session(standard.dataset, session_id, lambda d: keep_units(d, standard), cache)
    elif not keep_units(data, standard).all():
        raise ValueError("The data still has units that the standard filters out. Use keep_units first")
    rule = standard.split
    by = _valid(data, rule.by)
    span = data.recording.start[0], data.recording.end[-1]
    recording = np.column_stack([data.recording.start, data.recording.end])
    w = standard.windows
    within = _valid(data, w.within)
    if rule.rule == "published":
        table = _intervals(data, rule.by)
        splits = rules.published(by, _field(table, "split")[table.valid])
    elif rule.rule == "interleaved":
        splits = rules.interleaved(
            span, by, chunk=rule.chunk_s, gap=rule.gap_s, fractions=rule.fractions.model_dump(),
            eligible=rules.intersect(within, recording), window_s=w.length_s,
        )
    elif rule.rule == "chronological":
        splits = rules.chronological(span, by, rule.fractions.model_dump(), rule.gap_s)
    else:
        splits = rules.blockwise(by, rule.fractions.model_dump(), rule.gap_s)
    splits = {k: rules.intersect(v, recording) for k, v in splits.items()}

    windows = {k: rules.eval_windows(rules.intersect(within, v), w.bins, w.dt) for k, v in splits.items()}
    for name, (starts, _) in windows.items():
        if not len(starts):
            raise ValueError(f"{data.source.session_id} has no {name} window")
    heldout = np.zeros(len(data.units), dtype=bool)
    if standard.heldout_fraction:
        heldout = rules.heldout_mask(data.units.id, standard.heldout_fraction, seed=standard.heldout_seed)
    elif standard.heldout_field:
        heldout = _field(data.units, standard.heldout_field).astype(bool)
        if heldout.all() or not heldout.any():
            raise ValueError(f"units.{standard.heldout_field} must hold out some units, but not all")
    binned = BinnedCounts(data, w)
    if binned.counts is not None and not heldout[binned.rows].all():
        raise ValueError("Units with only binned counts have no spikes to use as input. Hold them out or filter them out")
    return Session(data, standard, splits, windows, heldout)


def keep_units(data, standard):
    """Boolean mask of the units that pass the filters of a standard."""
    mask = np.ones(len(data.units), dtype=bool)
    for text in standard.units.filters:
        field, compare, value = FILTER.match(text).groups()
        column = _field(data.units, field)
        if column.dtype == bool:
            if compare != "==" or value not in ("True", "False"):
                raise ValueError(f"{field} is a boolean. Write '{field} == True' or '{field} == False'")
            value = value == "True"
        elif np.issubdtype(column.dtype, np.number):
            value = float(value)
        mask &= OPERATORS[compare](column, value)
    if standard.units.drop_failed_probes:
        by = _valid(data, standard.split.by)
        for probe in data.probe_invalid.keys():
            bad = getattr(data.probe_invalid, probe)
            if len(rules.intersect(np.column_stack([bad.start, bad.end]), by)):
                mask &= data.units.probe_id != probe
    return mask


def _intervals(data, name):
    if name not in data.intervals.keys():
        raise ValueError(f"{data.source.dataset} has no intervals named {name!r}")
    return getattr(data.intervals, name)


def _field(table, name):
    if name not in table.keys():
        raise ValueError(f"No field {name!r}. Choose from {sorted(table.keys())}")
    return getattr(table, name)


def _valid(data, name):
    x = _intervals(data, name)
    return np.column_stack([x.start[x.valid], x.end[x.valid]])


def _inside(starts, length, split):
    i = np.searchsorted(split[:, 0], starts, side="right") - 1
    return (i >= 0) & (starts + length <= split[np.maximum(i, 0), 1])


def _events(signal, stamp, starts, bins, dt):
    """Return the number of events in each bin of a signal that holds events per second."""
    per_bin = getattr(signal, "sampling_rate", 0) * dt
    parts = round(per_bin)
    if parts < 1 or not np.isclose(parts, per_bin):
        raise ValueError("To count events, a bin must be a whole number of samples of the signal")
    rate, valid = _sample(signal, stamp, starts, bins * parts, dt / parts)
    count = np.round(rate * dt / parts).reshape(len(starts), bins, parts).sum(axis=2)
    return count, valid.reshape(len(starts), bins, parts).all(axis=2)


def _sample(signal, stamp, starts, bins, dt):
    """Return one value and one validity flag for each bin.

    A signal sampled once per bin gives the sample that falls in the bin, as in
    BrainWideBench. Any other signal is interpolated linearly at the bin center. ``stamp``
    says what a timestamp means: an instant, or the start or end of a source bin.
    """
    times = signal.timestamps
    if stamp == "end":
        times = times - 1 / signal.sampling_rate
    if np.isclose(getattr(signal, "sampling_rate", 0) * dt, 1):
        first = np.ceil((starts - times[0]) / dt - 1e-9).astype(int)
        index = first[:, None] + np.arange(bins)
        inside = (index >= 0) & (index < len(times))
        index = np.where(inside, index, 0)
        valid = inside & signal.valid[index]
        return np.where(valid, signal.value[index], 0.0), valid
    if stamp != "instant":
        times = times + 0.5 / signal.sampling_rate
    centers = starts[:, None] + (np.arange(bins) + 0.5) * dt
    right = np.clip(np.searchsorted(times, centers, side="right"), 1, len(times) - 1)
    left = right - 1
    valid = (centers >= times[left]) & (centers <= times[right]) & signal.valid[left] & signal.valid[right]
    valid &= times[right] - times[left] <= MAX_SAMPLE_GAP_S
    share = (centers - times[left]) / (times[right] - times[left])
    a, b = (np.where(valid, signal.value[i], 0.0) for i in (left, right))
    return a + share * (b - a), valid
