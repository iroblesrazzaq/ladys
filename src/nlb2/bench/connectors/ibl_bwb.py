"""IBL BrainWideBench. The files already are torch_brain HDF5, so this only renames fields."""

import numpy as np
from torch_brain.data import ArrayDict, Data, Interval, IrregularTimeSeries, RegularTimeSeries

VERSION = 2

# name: (group, value field, valid field, unit, timestamp)
SIGNALS = {
    "wheel_speed": ("wheel", "wheel_speed", None, "rad/s", "instant"),
    "whisker_motion_energy": ("whisker", "whisker_motion_energy", None, "arbitrary", "instant"),
    "left_paw_speed": ("paws", "left_paw_speed", "is_left_paw_confident", "pixel/s", "instant"),
    "right_paw_speed": ("paws", "right_paw_speed", "is_right_paw_confident", "pixel/s", "instant"),
    "licking_rate": ("licks", "licking_rate", None, "lick/s", "start"),
}
TRIAL_FIELDS = (
    "stim_on_time", "movement_onset_time", "feedback_time", "choice", "reward", "stimulus_contrast", "trial_index",
)
UNIT_FIELDS = ("label", "firing_rate", "region_allen", "region_beryl", "region_cosmos")


def load(paths, keep=None):
    (path,) = paths
    with Data.load(path) as raw:
        units = ArrayDict(
            id=raw.units.id.astype(str), probe_id=raw.units.probe_id.astype(str),
            **{k: getattr(raw.units, k) for k in UNIT_FIELDS},
        )
        trials = raw.trials
        # Union of the target windows of valid trials. The published splits count this time.
        task = raw.task_aligned_intervals.domain
        recording = Interval(raw.domain.start.copy(), raw.domain.end.copy())
        signals = {}
        for name, (group, value, valid, *_) in SIGNALS.items():
            x = getattr(raw, group)
            values = getattr(x, value).astype(float)
            good = np.isfinite(values)
            signals[name] = RegularTimeSeries(
                sampling_rate=x.sampling_rate, domain_start=x.domain.start[0], value=values,
                valid=good & getattr(x, valid) if valid else good,
            )
        data = Data(
            source=Data(
                dataset="ibl_bwb", session_id=raw.session.id, subject_id=raw.subject.id,
                connector_version=VERSION,
                clock="IBL session clock, zero near the start of the spike recording; trials, wheel and video share it",
            ),
            domain=recording,
            recording=recording,
            probes=ArrayDict(id=raw.probes.id.astype(str)),
            probe_invalid=Data(domain=recording),
            units=units,
            intervals=Data(
                domain=recording,
                trials=Interval(
                    trials.start, trials.end, valid=trials.is_valid.astype(bool),
                    timekeys=["stim_on_time", "movement_onset_time", "feedback_time"],
                    **{k: getattr(trials, k) for k in TRIAL_FIELDS},
                ),
                task=Interval(task.start, task.end, valid=np.ones(len(task), dtype=bool)),
            ),
            signals=Data(domain=recording, **signals),
            signal_info=ArrayDict(
                name=np.array(list(SIGNALS)), unit=np.array([s[3] for s in SIGNALS.values()]),
                timestamp=np.array([s[4] for s in SIGNALS.values()]),
            ),
        )
        times, index = raw.spikes.timestamps, raw.spikes.unit_index.astype(np.int64)
        if keep is not None:
            mask = keep(data)
            row = np.where(mask, np.cumsum(mask) - 1, -1)
            data.units = units.select_by_mask(mask)
            times, index = times[mask[index]], row[index[mask[index]]]
        data.spikes = IrregularTimeSeries(timestamps=times, unit_index=index, domain=data.recording)
    return data
