"""Compare our IBL splits and targets with the ones that BrainWideBench publishes.

Runs only for sessions that are already in the data cache.
"""

import numpy as np
import pytest

pytest.importorskip("torch_brain")
from torch_brain.data import Data

from nlb2.bench import load_standard, lock, prepare
from nlb2.data._catalog import catalog
from nlb2.data.transfer import _paths

SESSIONS = {
    sid: next(iter(_paths(s.files, None)))
    for sid, s in catalog("ibl_bwb").sessions.items() if s.source_group == "eval"
}
EVENTS = {
    "wheel_speed": ("movement_window", "wheel", "wheel_speed", None),
    "whisker_motion_energy": ("movement_window", "whisker", "whisker_motion_energy", None),
    "left_paw_speed": ("movement_window", "paws", "left_paw_speed", "is_left_paw_confident"),
    "right_paw_speed": ("movement_window", "paws", "right_paw_speed", "is_right_paw_confident"),
    "licking_rate": ("licking_window", "licks", "licking_rate", None),
}


@pytest.fixture(params=sorted(SESSIONS))
def session_id(request):
    if not SESSIONS[request.param].is_file():
        pytest.skip("not in the data cache")
    return request.param


def published(raw, rule, split):
    x = getattr(raw, f"{rule}_{split}_domain")
    return np.column_stack([x.start, x.end])


def test_splits_and_mask(session_id):
    co, de = (prepare(load_standard(f"ibl-{t}-v1-draft"), session_id) for t in ("cosmooth", "decoding"))
    with Data.load(SESSIONS[session_id]) as raw:
        # TS2 supplies the trial-aligned boundaries. NLB2 assigns its own labels.
        def ordered(rows):
            spans = np.concatenate(rows)
            return spans[np.argsort(spans[:, 0])]

        ts2 = ordered([published(raw, "ts2", split) for split in co.splits])
        # The first published chunk of 6713a4a7 ends before its first task interval.
        task = raw.task_aligned_intervals.domain
        usable = [
            np.any(np.minimum(b, task.end) - np.maximum(a, task.start) >= co.standard.windows.length_s)
            for a, b in ts2
        ]
        np.testing.assert_allclose(ordered(list(co.splits.values())), ts2[usable], atol=1e-6, rtol=0)
        for split in ("train", "val", "test"):
            np.testing.assert_allclose(de.splits[split], published(raw, "ts1", split), atol=1e-6, rtol=0)
        assert list(co.data.units.id) == list(raw.units.id.astype(str))
        assert co.heldout[raw.units.ts2_co_smoothing_is_held_out_test.astype(bool)].all()
    assert lock.verify(co) == lock.verify(de) == "locked"


def test_targets(session_id):
    s = prepare(load_standard("ibl-decoding-v1-draft"), session_id)
    with Data.load(SESSIONS[session_id]) as raw:
        tasks = raw.task_aligned_intervals
        for split in ("train", "val", "test"):
            allowed = getattr(raw, f"ts1_{split}_domain") & tasks.domain
            for name in s.standard.targets:
                window, group, field, mask = EVENTS.get(name, (name, None, name, None))
                x = getattr(tasks, window)
                if mask:
                    x = x.select_by_mask(getattr(x, mask.replace("is_", "num_")) > 0)
                usable = allowed & getattr(raw, group).domain if group else allowed
                starts = np.array([a for a in x.start if ((usable.start <= a + 1e-6) & (a + 1 <= usable.end + 1e-6)).any()])
                ours = s.target(name, split)
                np.testing.assert_allclose(ours.starts, starts, atol=1e-6, rtol=0, err_msg=f"{name} {split}")
                if group is None:
                    np.testing.assert_array_equal(ours.values, getattr(x, field)[np.isin(x.start, starts)])
                    continue
                for i in range(0, len(starts), 10):
                    part = getattr(raw, group).slice(starts[i], starts[i] + 1)
                    good = getattr(part, mask) if mask else np.ones(50, dtype=bool)
                    expected = getattr(part, field)
                    if name == "licking_rate":
                        expected = np.round(expected / 50)
                    np.testing.assert_array_equal(ours.valid[i], good)
                    np.testing.assert_allclose(ours.values[i][good], expected[good])


def test_relative_event_clock(session_id):
    s = prepare(load_standard("ibl-decoding-v1-draft"), session_id)
    trials = s.data.intervals.trials
    i = np.flatnonzero(trials.valid)[0]
    a, b = trials.start[i], trials.end[i]
    for reset in (False, True):
        sample = s.data.slice(a, b, reset_origin=reset).intervals.trials
        for key in ("movement_onset_time", "stim_on_time", "feedback_time"):
            expected = getattr(trials, key)[i] - (a if reset else 0)
            np.testing.assert_allclose(getattr(sample, key), [expected])
