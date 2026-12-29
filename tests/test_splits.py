"""Check time splits, neuron masks and evaluation windows on small recordings."""

import numpy as np
import pytest

from nlb2.data.splits import (
    SPLITS, blockwise, chronological, eval_windows, heldout_mask, interleaved, within,
)


def trials(starts, length=2.0):
    starts = np.asarray(starts, dtype=float)
    return np.column_stack([starts, starts + length])


def smallest_gap(splits):
    rows = sorted((*x, k) for k in SPLITS for x in splits[k])
    return min(b[0] - a[1] for a, b in zip(rows, rows[1:]) if a[2] != b[2])


def test_chronological_counts_trial_time():
    # 100 trials in the first 1000 s, then 1000 s without trials.
    t = trials(np.arange(100) * 10.0)
    s = chronological((0, 2000), t)
    np.testing.assert_allclose(s["train"], [[0, 392]])
    assert [len(within(t, s[k])) for k in SPLITS] == [40, 18, 38]
    assert smallest_gap(s) >= 20
    assert s["test"][0, 1] == 2000


def test_interleaved_pattern_gap_and_tail():
    t = trials(np.arange(1, 1500, 7))
    s = interleaved((0, 3000), t)
    assert {k: len(s[k]) for k in SPLITS} == {"train": 2, "val": 1, "test": 2}
    assert s["train"][0, 0] == 0 and s["test"][0, 0] < s["train"][1, 0] < s["val"][0, 0]
    assert smallest_gap(s) >= 20
    for start, end in np.concatenate([s[k] for k in SPLITS]):
        assert not ((t[:, 0] < start) & (start < t[:, 1])).any()
        assert not ((t[:, 0] < end) & (end < t[:, 1])).any()


def test_interleaved_moves_edges_off_trials():
    # The first trial is mostly before 300 s, the second mostly after 600 s.
    t = [[297, 301], [350, 352], [599, 604], [650, 652], [950, 952], [1250, 1252]]
    s = interleaved((0, 1500), t)
    assert s["train"][0, 1] == 301
    assert s["test"][0, 1] == 599
    with pytest.raises(ValueError, match="longer chunks"):
        interleaved((0, 1500), [[290, 610]])


def test_blockwise_covers_every_block():
    blocks = [[0, 300], [310, 910]]
    s = blockwise(blocks)
    np.testing.assert_allclose(s["train"], [[0, 120], [320, 556]])
    np.testing.assert_allclose(s["val"], [[140, 180], [576, 674]])
    np.testing.assert_allclose(s["test"], [[200, 300], [694, 910]])
    assert smallest_gap(s) == pytest.approx(20)
    with pytest.raises(ValueError, match="too short"):
        blockwise([[0, 90]])


def test_mask_is_nested_and_ignores_order():
    ids = np.array([f"unit-{i}" for i in range(103)])
    small, large = heldout_mask(ids, 0.1), heldout_mask(ids)
    assert small.sum() == 10 and large.sum() == 21
    assert large[small].all()
    order = np.random.default_rng(0).permutation(len(ids))
    np.testing.assert_array_equal(heldout_mask(ids[order]), large[order])
    with pytest.raises(ValueError, match="unique"):
        heldout_mask(["a", "a"])
    with pytest.raises(ValueError, match="input unit"):
        heldout_mask(["a"])


def test_windows_score_each_bin_once():
    starts, scored = eval_windows([[10, 12.41], [20, 21], [30, 30.9]])
    np.testing.assert_allclose(starts, [10, 11, 11.4, 20])
    assert scored.sum(axis=1).tolist() == [50, 50, 20, 50]
    assert scored[2, 30:].all() and not scored[2, :30].any()
    bins = np.round((starts[:3, None] - 10) / 0.02 + np.arange(50)).astype(int)[scored[:3]]
    assert sorted(bins) == list(range(120))
    starts, scored = eval_windows([[0, 0.5]])
    assert starts.shape == (0,) and scored.shape == (0, 50)


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="sorted"):
        blockwise([[5, 6], [0, 1]])
    with pytest.raises(ValueError, match="No usable time in the val"):
        interleaved((0, 600), trials(np.arange(0, 590, 10)))
    with pytest.raises(ValueError, match="sum to one"):
        chronological((0, 100), trials([1, 5]), (0.5, 0.2, 0.2))
