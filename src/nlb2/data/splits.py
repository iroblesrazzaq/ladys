"""Within-session time splits, held-out neuron masks and evaluation windows.

Intervals are float arrays of shape (n, 2) with start and end in seconds, sorted and
non-overlapping. Each split function returns {"train", "val", "test"} intervals. Data from
different splits is at least ``gap`` seconds apart, and the later split loses that time.
"""

import hashlib
from collections.abc import Mapping
from fractions import Fraction

import numpy as np

SPLITS = ("train", "val", "test")
DEFAULT_FRACTIONS = (0.4, 0.2, 0.4)


def ordered_fractions(values):
    """Use the same train, val, test order regardless of the order of YAML keys."""
    if isinstance(values, Mapping):
        if set(values) != set(SPLITS):
            raise ValueError("Specify train, val and test fractions")
        values = tuple(values[k] for k in SPLITS)
    if (len(values) != 3 or not np.isfinite(values).all() or min(values) <= 0
            or not np.isclose(sum(values), 1, rtol=0, atol=1e-9)):
        raise ValueError("Need three positive fractions that sum to one")
    return values


def _intervals(x):
    x = np.asarray(x, dtype=float).reshape(-1, 2)
    if not np.isfinite(x).all() or (x[:, 1] < x[:, 0]).any() or (x[1:, 0] < x[:-1, 1]).any():
        raise ValueError("Intervals must be finite, sorted and non-overlapping")
    return x


def _checked(splits):
    for name in SPLITS:
        if not len(splits[name]):
            raise ValueError(f"No usable time in the {name} split")
    return splits


def chronological(recording, trials, fractions=DEFAULT_FRACTIONS, gap=20.0):
    """BrainWideBench TS1. Cut at fractions of cumulative trial time, never inside a trial."""
    fractions = ordered_fractions(fractions)
    first, last = recording
    trials = np.clip(_intervals(trials), first, last)
    trials = trials[trials[:, 1] > trials[:, 0]]
    if not len(trials):
        raise ValueError("No trials inside the recording")
    elapsed = np.cumsum(trials[:, 1] - trials[:, 0])

    def cut(fraction):
        target = fraction * elapsed[-1]
        i = min(np.searchsorted(elapsed, target), len(trials) - 1)
        before = elapsed[i - 1] if i else 0.0
        return trials[i, 0] if target - before <= elapsed[i] - target else trials[i, 1]

    def after_gap(time):
        time += gap
        inside = (trials[:, 0] < time) & (time < trials[:, 1])
        return trials[inside, 1][0] if inside.any() else time

    train_end, val_end = cut(fractions[0]), cut(fractions[0] + fractions[1])
    edges = {
        "train": (first, train_end),
        "val": (after_gap(train_end), val_end),
        "test": (after_gap(val_end), last),
    }
    return _checked({k: np.array([v]) if v[0] < v[1] else np.empty((0, 2)) for k, v in edges.items()})


def _chunk_labels(n, fractions):
    """Largest remainders with a minimum of one chunk, then spread each quota over time."""
    if n < len(SPLITS):
        raise ValueError(f"Only {n} usable chunks for train, val and test. Try shorter chunks")

    # Exact decimal ratios avoid breaking ties like 0.7 * 5 versus 0.1 * 5.
    weights = [Fraction(str(f)) for f in fractions]
    quotas = [n * weight / sum(weights) for weight in weights]
    counts = [max(1, int(q)) for q in quotas]
    while sum(counts) < n:
        i = max(range(3), key=lambda i: quotas[i] - counts[i])
        counts[i] += 1
    while sum(counts) > n:
        donors = [i for i in range(3) if counts[i] > 1]
        i = max(donors, key=lambda i: (counts[i] - quotas[i], i))
        counts[i] -= 1

    # Largest deficit at each prefix, scaled by n. Ties go to train, val, test.
    assigned = np.zeros(3, dtype=int)
    counts = np.asarray(counts)
    labels = []
    for step in range(1, n + 1):
        i = np.argmax(step * counts - n * assigned)
        labels.append(SPLITS[i])
        assigned[i] += 1
    return np.asarray(labels)


def interleaved(recording, trials, chunk=300.0, gap=20.0, fractions=DEFAULT_FRACTIONS,
                *, eligible=None, window_s=0.0):
    """Allocate usable, trial-aligned chunks by count. Leave a gap before each new chunk.

    Eligible intervals already exclude recording outages. A window must fit within a
    single interval. Short tails and empty chunks never consume a partition's quota.
    """
    fractions = ordered_fractions(fractions)
    first, last = recording
    if not np.isfinite([first, last, chunk, gap, window_s]).all() or chunk <= 0 or min(gap, window_s) < 0:
        raise ValueError("Need a positive chunk length and nonnegative gap and window length")
    if chunk <= gap:
        raise ValueError("Chunk length must exceed the gap")
    trials = _intervals(trials)
    trials = trials[(trials[:, 0] >= first) & (trials[:, 1] <= last) & (trials[:, 1] > trials[:, 0])]
    eligible = trials if eligible is None else _intervals(eligible)
    edges = np.append(np.arange(first, last, chunk), last)
    for start, end in trials:
        cut = np.flatnonzero((edges > start) & (edges < end))
        if len(cut) > 1:
            raise ValueError("A trial spans more than two chunks. Use longer chunks")
        for i in cut:
            edges[i] = end if edges[i] - start >= end - edges[i] else start
    starts, ends = edges[:-1].copy(), edges[1:]
    for i in range(1, len(starts)):
        later = trials[trials[:, 0] >= ends[i - 1] + gap, 0]
        starts[i] = min(later[0], ends[i]) if len(later) else ends[i]
    chunks = []
    for a, b in zip(starts, ends):
        if not np.any((trials[:, 0] >= a) & (trials[:, 1] <= b)):
            continue
        overlap = np.minimum(eligible[:, 1], b) - np.maximum(eligible[:, 0], a)
        # Subtracting session timestamps can turn an exact 0.3 s window into 0.299999999999 s.
        if np.any((overlap > 0) & (overlap + 1e-9 >= window_s)):
            chunks.append((a, b))
    labels = _chunk_labels(len(chunks), fractions)
    chunks = np.asarray(chunks)
    return {k: chunks[labels == k] for k in SPLITS}


def blockwise(blocks, fractions=DEFAULT_FRACTIONS, gap=20.0):
    """Split every stimulus block chronologically, so that each split sees each stimulus."""
    fractions = ordered_fractions(fractions)
    splits = {k: [] for k in SPLITS}
    previous = -np.inf
    for start, end in _intervals(blocks):
        start = max(start, previous + gap)
        a, b = start + np.cumsum(fractions[:2]) * (end - start)
        parts = ((start, a), (a + gap, b), (b + gap, end))
        if any(lo >= hi for lo, hi in parts):
            raise ValueError(f"The block that ends at {end:g} s is too short for {gap:g} s gaps")
        for name, part in zip(SPLITS, parts):
            splits[name].append(part)
        previous = end
    return _checked({k: np.array(v).reshape(-1, 2) for k, v in splits.items()})


def published(intervals, names):
    """Use the split that the authors gave to each interval. It has no gap."""
    intervals, names = _intervals(intervals), np.asarray(names)
    if unknown := set(names) - set(SPLITS):
        raise ValueError(f"Unknown splits: {sorted(unknown)}")
    return _checked({k: intervals[names == k] for k in SPLITS})


def heldout_mask(unit_ids, fraction=0.2, salt="ts2_co_smoothing_test", *, seed=None):
    """Hold out the units that rank first by a hash of their ID.

    The ranking does not depend on unit order. With the default salt and seed, a larger fraction
    always contains the published 10% BrainWideBench test mask.
    """
    if seed is not None:
        salt = f"{salt}:{seed}"
    ids = [str(u) for u in unit_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("Unit IDs must be unique")
    count = max(1, round(fraction * len(ids)))
    if not 0 < fraction < 1 or count >= len(ids):
        raise ValueError("The mask must leave at least one input unit")
    ranked = sorted(range(len(ids)), key=lambda i: hashlib.sha256(f"{salt}:{ids[i]}".encode()).hexdigest())
    mask = np.zeros(len(ids), dtype=bool)
    mask[ranked[:count]] = True
    return mask


def within(intervals, split):
    """Keep the intervals that lie completely inside one interval of a split."""
    intervals, split = _intervals(intervals), _intervals(split)
    inside = (intervals[:, None, 0] >= split[:, 0]) & (intervals[:, None, 1] <= split[:, 1])
    return intervals[inside.any(axis=1)]


def intersect(a, b):
    """Return the time that lies in both sets of intervals."""
    a, b = _intervals(a), _intervals(b)
    lo = np.maximum(a[:, None, 0], b[:, 0])
    hi = np.minimum(a[:, None, 1], b[:, 1])
    return np.column_stack([lo[lo < hi], hi[lo < hi]])


def eval_windows(intervals, bins=50, dt=0.02):
    """Return window start times and a (window, bin) mask that scores each bin once.

    Windows follow each other without overlap. A partial tail gets one more full window
    that ends at the last complete bin, and only its new bins are scored. Intervals
    shorter than one window are skipped.
    """
    starts, scored = [], []
    for start, end in _intervals(intervals):
        total = int(np.floor((end - start) / dt + 1e-6))
        if total < bins:
            continue
        offsets = list(range(0, total - bins + 1, bins))
        new = [bins] * len(offsets)
        if total % bins:
            offsets.append(total - bins)
            new.append(total % bins)
        starts += [start + o * dt for o in offsets]
        scored += [np.arange(bins) >= bins - n for n in new]
    return np.array(starts), np.array(scored, dtype=bool).reshape(-1, bins)
