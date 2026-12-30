"""Single-session loaders. A model transform sees only permitted neural events."""

from copy import copy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch_brain.batching import collate
from torch_brain.data import ArrayDict, Data, Interval, IrregularTimeSeries
from torch_brain.datasets import Dataset as RecordingDataset
from torch_brain.datasets import DatasetIndex
from torch_brain.samplers import RandomFixedWindowSampler

from nlb2.data import DataModule, splits
from nlb2.preprocessing import apply_preprocessing

from . import lock
from .connectors import CONNECTORS
from .recordings import PERSISTED, recording_path
from .session import BinnedCounts, _valid, keep_units, prepare
from .standard import load_standard


class BenchmarkDataModule(DataModule):
    """Use one benchmark standard instead of a legacy dataset recipe."""

    def __init__(self, standard, session_id, *, cache=None, seed=42, in_memory=False,
                 batch_size=32, num_workers=0, pin_memory=False, preprocessing=None):
        if isinstance(standard, (str, Path)):
            standard = load_standard(standard)
        super().__init__(standard, batch_size, preprocessing, num_workers, pin_memory)
        self.session_id, self.cache = session_id, cache
        self.seed, self.in_memory = seed, in_memory

    def setup(self):
        standard, sid = self.config, self.session_id
        if sid not in standard.session_ids():
            raise ValueError(f"{sid} is outside {standard.name}")
        if standard.dataset in PERSISTED:
            path = recording_path(standard.dataset, sid, self.cache)
            # Plan splits from metadata only. Never hand an open HDF5 file to workers.
            with Data.load(path) as data:
                events = data.spikes.materialize() if self.in_memory else None
                del data.spikes
                data.materialize()
                keep = keep_units(data, standard)
                data.units = data.units.select_by_mask(keep)
                session = prepare(standard, data=data)
        else:
            # NLB'21 has two clocks and published windows. Reuse the existing connector.
            session = prepare(standard, sid, cache=self.cache)
            path, events = None, session.data.spikes
            keep = np.ones(len(session.data.units), dtype=bool)

        self._session = session
        self.train_dataset = _Windows(session, "train", path, events, keep)
        self.valid_dataset = _Windows(session, "val", path, events, keep)
        self.test_dataset = _Windows(session, "test", path, events, keep)

    def check_lock(self):
        """Compare the session with the lock file. Return a record of what the run uses.

        Raise LockError if a shipped standard gives other units, spikes, masks, splits, windows or counts.
        """
        session, standard = self._session, self.config
        events, rows = self.train_dataset.events, self.train_dataset.rows
        if events is None:  # Read all spikes once for the hash. The loaders stay lazy.
            with Data.load(self.train_dataset.path) as data:
                events = data.spikes.materialize()
        rows = rows[events.unit_index]
        used = rows >= 0
        view = copy(self.train_dataset)
        view.events = events

        def counts(starts):
            view.starts, view.masks = starts, np.ones((len(starts), 1), dtype=bool)
            for i in range(len(starts)):
                item = view[i]
                yield item["spikes"], item.get("heldout_spikes", item["spikes"][:, :0])

        found = lock.describe(session, (events.timestamps[used], rows[used]), counts)
        return {
            "standard": standard.label,
            "standard_sha256": standard.digest,
            "connector_version": CONNECTORS[standard.dataset].VERSION,
            "lock": lock.verify(session, found),
            "session": {"id": self.session_id, **found},
        }

    @property
    def n_neurons(self):
        return int((~self._session.heldout).sum())

    @property
    def n_time(self):
        return self.config.windows.bins

    @property
    def unit_ids(self):
        """Stable input and target order for the model's vocabularies and readout."""
        ids = self._session.data.units.id
        held = self._session.heldout
        return ids[~held], ids[held]

    def _loader(self, dataset, transform, *, sampler=None, shuffle=False):
        view = copy(dataset)
        view.transform = transform
        if self.preprocessing.observations:
            if transform is not None:
                raise ValueError("Use observation preprocessing or a model transform, not both")
            view.preprocessing = self.preprocessing
        return DataLoader(
            view, batch_size=self.batch_size, num_workers=self.num_workers,
            pin_memory=self.pin_memory, collate_fn=collate, sampler=sampler,
            shuffle=shuffle, generator=torch.Generator().manual_seed(self.seed),
        )

    def train_loader(self, shuffle=True, *, transform=None):
        # Reuse the loader across epochs. Its own RNG drives both jitter and shuffling.
        if self.config.split.rule == "published" or not shuffle:
            return self._loader(self.train_dataset, transform, shuffle=shuffle)
        w = self.config.windows
        within = _valid(self._session.data, w.within)
        spans = splits.intersect(within, self._session.splits["train"])
        sampler = RandomFixedWindowSampler(
            sampling_intervals={self.session_id: Interval(spans[:, 0], spans[:, 1])},
            window_length=w.length_s, generator=torch.Generator().manual_seed(self.seed),
        )
        return self._loader(self.train_dataset, transform, sampler=sampler)

    def valid_loader(self, *, transform=None):
        return self._loader(self.valid_dataset, transform)

    def test_loader(self, *, transform=None):
        return self._loader(self.test_dataset, transform)

    def target_loader(self, name, split, *, transform=None):
        """Fixed windows for a behavioral readout on an already fitted representation."""
        target = self._session.target(name, split)
        dataset = copy(self.train_dataset)
        dataset.starts, dataset.masks = target.starts, target.valid
        dataset.targets = target.values
        return self._loader(dataset, transform)


class _Windows(Dataset):
    def __init__(self, session, split, path, events, keep):
        self.path, self.events = path, events
        self.sid = session.data.source.session_id
        self.w = session.standard.windows
        self.starts, self.masks = session.windows[split]
        self.units = ArrayDict(id=session.data.units.id[~session.heldout])
        self.hidden = session.heldout
        self.binned = BinnedCounts(session.data, self.w)
        self.rows = np.where(keep, np.cumsum(keep) - 1, -1)
        self.targets = self.transform = self.preprocessing = None

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, item):
        if isinstance(item, DatasetIndex):
            index, mask = item, np.ones(self.w.bins, dtype=bool)
        else:
            start, mask = self.starts[item], self.masks[item]
            index = DatasetIndex(self.sid, start, start + self.w.length_s)

        if self.events is None:
            # Each worker opens its own lazy recording. Slice only the spike stream.
            reader = RecordingDataset(dataset_dir=self.path.parent, recording_ids=[self.sid])
            self.events = reader.get_recording(self.sid).spikes
        events = self.events.slice(index.start, index.end, reset_origin=True)

        rows = self.rows[events.unit_index]
        used = rows >= 0
        rows, times = rows[used], events.timestamps[used]
        bins = np.minimum((times / self.w.dt).astype(int), self.w.bins - 1)
        width = len(self.hidden)
        flat = np.bincount(bins * width + rows, minlength=self.w.bins * width)
        counts = flat.reshape(self.w.bins, width).astype(np.float32)
        self.binned.fill(counts[None], [index.start])
        visible = ~self.hidden
        if self.transform is None:
            inputs = counts[:, visible]
        else:
            # Drop hidden events, labels and unit IDs before any model code runs.
            take = visible[rows]
            domain = Interval(0., self.w.length_s)
            spikes = IrregularTimeSeries(times[take], unit_index=(np.cumsum(visible) - 1)[rows[take]], domain=domain)
            inputs = self.transform(Data(domain=domain, spikes=spikes, units=self.units, session=Data(id=self.sid)))
        result = {"spikes": inputs, "start": index.start, "score_mask": mask, "dt": self.w.dt}
        if self.preprocessing is not None:
            # Smooth the visible counts of this window only. All targets stay raw counts.
            result["raw_spikes"] = inputs
            result["spikes"] = apply_preprocessing(torch.from_numpy(inputs)[None], self.preprocessing)[0]
        if self.hidden.any():
            result["heldout_spikes"] = counts[:, self.hidden]
        if self.targets is not None:
            result["target"] = self.targets[item]
        return result
