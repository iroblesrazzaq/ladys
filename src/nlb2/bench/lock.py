"""Lock files pin the units, spikes, neuron mask, splits, windows, counts and targets of every session.

The code builds splits and counts again on every run. The lock proves that they did not change.
"""

import hashlib
import json
from functools import partial

import numpy as np

from nlb2.data.splits import SPLITS

from .connectors import CONNECTORS
from .standard import STANDARDS


class LockError(ValueError):
    """The rebuilt data differs from the locked data."""


def describe(session, spikes=None, counts=None):
    """Return hashes, and counts that help a person to find the cause of a difference.

    ``spikes`` gives (times, unit rows) if the session data was loaded without spikes.
    ``counts`` maps window starts to one (input, held-out) pair of count arrays per window. A
    loader passes its own, so that the lock covers the arrays that a model receives.
    """
    data, standard = session.data, session.standard
    if spikes is None:
        spikes = data.spikes.timestamps, data.spikes.unit_index
    if counts is None:
        counts = partial(_counts, session)
    # Unit order is part of the hash, because models and masks index units by row.
    units = [str(u) for u in data.units.id]
    out = {
        "units": len(units),
        "heldout_units": int(session.heldout.sum()),
        "seconds": {k: round(float(np.diff(session.splits[k]).sum()), 3) for k in SPLITS},
        "windows": {k: len(session.windows[k][0]) for k in SPLITS},
        "units_sha256": _hash(units),
        "spikes_sha256": _hash(*spikes),
        "heldout_sha256": _hash([u for u, h in zip(units, session.heldout) if h]),
        "splits_sha256": _hash(*[session.splits[k] for k in SPLITS]),
        "windows_sha256": _hash(*[a for k in SPLITS for a in session.windows[k]]),
        "counts_sha256": _hash_counts(counts(session.windows[k][0]) for k in SPLITS),
    }
    if standard.targets:
        out["targets"] = {}
        for name in standard.targets:
            if session.missing(name):
                out["targets"][name] = None
                continue
            parts = {k: session.target(name, k) for k in SPLITS}
            arrays = [a for p in parts.values() for a in (p.starts, p.valid, p.values)]
            out["targets"][name] = {
                "windows": {k: len(p.starts) for k, p in parts.items()}, "sha256": _hash(*arrays),
            }
            if standard.targets[name].align:  # These windows are not the standard windows.
                out["targets"][name]["counts_sha256"] = _hash_counts(counts(p.starts) for p in parts.values())
    return out


def build(standard, descriptions):
    """Return the contents of a lock file. ``descriptions`` maps session ID to ``describe``."""
    return {
        "standard": standard.name,
        "standard_sha256": standard.digest,
        "connector_version": CONNECTORS[standard.dataset].VERSION,
        "sessions": dict(sorted(descriptions.items())),
    }


def path(standard):
    return STANDARDS / f"{standard.name}.lock.json"


def write(standard, descriptions):
    if set(descriptions) != set(standard.session_ids()):
        raise ValueError("A lock file needs every session of the standard")
    path(standard).write_text(json.dumps(build(standard, descriptions), indent=1) + "\n")


def read(standard):
    """Return the lock file, or None for a changed standard. Raise LockError if it does not fit."""
    if not standard.is_official:
        return None
    if not path(standard).is_file():
        raise LockError(f"{standard.name} has no lock file")
    lock = json.loads(path(standard).read_text())
    if lock["standard_sha256"] != standard.digest:
        raise LockError(f"The lock file of {standard.name} belongs to other settings")
    version = CONNECTORS[standard.dataset].VERSION
    if lock["connector_version"] != version:
        raise LockError(f"The lock file uses connector {lock['connector_version']}, the code has {version}")
    return lock


def verify(session, found=None):
    """Return "locked", or "custom" for a changed standard. Raise LockError on a difference.

    ``found`` is the result of ``describe``, if the caller already has it.
    """
    standard = session.standard
    lock = read(standard)
    if lock is None:
        return "custom"
    sid = session.data.source.session_id
    expected = lock["sessions"].get(sid)
    if expected is None:
        raise LockError(f"{sid} is not in the lock file of {standard.name}")
    found = describe(session) if found is None else found
    if expected != found:
        changed = sorted(k for k in expected.keys() | found.keys() if expected.get(k) != found.get(k))
        raise LockError(f"{standard.name}, session {sid}: these parts changed: {', '.join(changed)}")
    return "locked"


def _counts(session, starts):
    hidden = session.heldout
    for i in range(0, len(starts), 256):  # All windows of an Allen session need about 1 GB.
        for x in session.counts(starts[i:i + 256]):
            yield x[:, ~hidden], x[:, hidden]


def _hash_counts(splits):
    digest = hashlib.sha256()
    for split, windows in zip(SPLITS, splits, strict=True):
        digest.update(split.encode())
        for pair in windows:
            for x in pair:
                digest.update(str(x.shape).encode())
                digest.update(np.asarray(x).astype("<u4").tobytes())
    return digest.hexdigest()


def _hash(*parts):
    digest = hashlib.sha256()
    for part in parts:
        x = np.asarray(part)
        if x.dtype.kind == "f":  # Times: round to 1 us, so that hashes agree across machines.
            x = np.where(np.isfinite(x), np.round(x * 1e6), -(2**62)).astype("<i8")
        elif x.dtype.kind in "iu":
            x = x.astype("<i8")
        elif x.dtype.kind == "b":
            x = x.astype("u1")
        else:
            x = np.frombuffer("\n".join(map(str, x)).encode(), dtype="u1")
        digest.update(str(np.asarray(part).shape).encode())
        digest.update(x.tobytes())
    return digest.hexdigest()
