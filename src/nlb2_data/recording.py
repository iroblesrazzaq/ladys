"""Read spike windows from BWB selected_units HDF5 or Allen VCN session NWB."""

from __future__ import annotations

from bisect import bisect_left
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


@dataclass(frozen=True)
class SpikeWindow:
    """Spike times in recording seconds, indexed into a stable unit table."""

    start: float
    stop: float
    unit_ids: np.ndarray
    timestamps: np.ndarray
    unit_index: np.ndarray

    def slice(self, start: float, stop: float) -> SpikeWindow:
        """Reuse a loaded block for repeated trial windows in absolute seconds."""
        if not self.start <= start < stop <= self.stop:
            raise ValueError("Subwindow must be inside the loaded block")
        left, right = np.searchsorted(self.timestamps, [start, stop])
        return SpikeWindow(
            start,
            stop,
            self.unit_ids,
            self.timestamps[left:right],
            self.unit_index[left:right],
        )

    def counts(self, bins: int) -> np.ndarray:
        """Count spikes in equal [left, right) bins, including silent units."""
        if not isinstance(bins, int) or bins <= 0:
            raise ValueError("bins must be a positive integer")
        edges = np.linspace(self.start, self.stop, bins + 1)
        index = np.searchsorted(edges, self.timestamps, side="right") - 1
        out = np.zeros((bins, len(self.unit_ids)), dtype=np.int64)
        np.add.at(out, (index, self.unit_index), 1)
        return out

    def to_torch_brain(self):
        """Create an in-memory spike-only Data object with absolute timestamps."""
        from torch_brain.data import ArrayDict, Data, Interval, IrregularTimeSeries

        domain = Interval(start=np.array([self.start]), end=np.array([self.stop]))
        return Data(
            domain=domain,
            units=ArrayDict(id=self.unit_ids.copy()),
            spikes=IrregularTimeSeries(
                domain=domain,
                timestamps=self.timestamps.copy(),
                unit_index=self.unit_index.copy(),
            ),
        )


class Recording:
    """Metadata and window access. The underlying HDF5 handle belongs to open_recording."""

    def __init__(self, file, qc):
        self._file = file
        if (
            "spikes/timestamps" in file
            and "trials/trial_index" in file
            and "session" in file
        ):
            self.dataset = "ibl_bwb"
            self.id = file["session"].attrs["id"]
            self.event_types = ("trials",)
            self.domains = tuple(sorted(k for k in file if k.endswith("_domain")))
            self.unit_ids = file["units/id"].asstr()[:]
            self._times = file["spikes/timestamps"]
        elif (
            "units/spike_times_index" in file
            and "intervals/flashes_presentations" in file
        ):
            self.dataset = "allen_vcn"
            self.id = file["identifier"].asstr()[()]
            self.event_types = tuple(sorted(file["intervals"]))
            self.domains = ()
            u = file["units"]
            self._rows = np.arange(len(u["id"]))
            if qc == "allen_default":
                self._rows = np.flatnonzero(
                    (u["quality"].asstr()[:] == "good")
                    & (u["isi_violations"][:] < 0.5)
                    & (u["amplitude_cutoff"][:] < 0.1)
                    & (u["presence_ratio"][:] > 0.9)
                )
            self.unit_ids = u["id"][:][self._rows]
            self._times = u["spike_times"]
            self._offsets = np.concatenate(
                ([0], u["spike_times_index"][:].astype(np.int64))
            )
        else:
            raise ValueError(
                "Expected a BrainWideBench recording or Allen VCN session NWB"
            )
        if qc is not None and (self.dataset != "allen_vcn" or qc != "allen_default"):
            raise ValueError(f"Unsupported QC for {self.dataset}: {qc}")
        if isinstance(self.id, bytes):
            self.id = self.id.decode()
        self.unit_ids.setflags(write=False)

    def events(self, name):
        """Return source IDs, start seconds and stop seconds without filtering."""
        if name not in self.event_types:
            raise ValueError(
                f"Unknown event type {name}. Choose from {self.event_types}"
            )
        if self.dataset == "ibl_bwb":
            g = self._file["trials"]
            return g["trial_index"][:], g["start"][:], g["end"][:]
        g = self._file["intervals"][name]
        return g["id"][:], g["start_time"][:], g["stop_time"][:]

    def intervals(self, name):
        """Return published time ranges without assigning trials to splits."""
        if name not in self.domains:
            raise ValueError(f"Unknown domain {name}. Choose from {self.domains}")
        g = self._file[name]
        return g["start"][:], g["end"][:]

    def spikes(self, start, stop):
        """Read a half-open range in recording seconds. No alignment or rebinning."""
        start, stop = float(start), float(stop)
        if not np.isfinite([start, stop]).all() or stop <= start:
            raise ValueError("Expected finite start < stop")
        if self.dataset == "ibl_bwb":
            left = bisect_left(self._times, start)
            right = bisect_left(self._times, stop, left)
            times = self._times[left:right]
            units = self._file["spikes/unit_index"][left:right]
        else:
            # The NWB spike vector is sorted separately within each unit.
            parts = []
            for row in self._rows:
                lo, hi = self._offsets[row : row + 2]
                left = bisect_left(self._times, start, int(lo), int(hi))
                right = bisect_left(self._times, stop, left, int(hi))
                parts.append(self._times[left:right])
            times = np.concatenate(parts) if parts else np.empty(0)
            units = np.repeat(np.arange(len(parts)), [len(part) for part in parts])
            order = np.argsort(times, kind="stable")
            times, units = times[order], units[order]
        return SpikeWindow(start, stop, self.unit_ids, times, units)


@contextmanager
def open_recording(path: str | Path, *, qc=None):
    """Open an existing file read-only, without network access or a cache receipt."""
    with h5py.File(Path(path).expanduser(), "r") as file:
        yield Recording(file, qc)
