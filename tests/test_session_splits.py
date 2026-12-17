import hashlib
from collections import Counter

import pytest

from nlb2.data import catalog, session_splits
from nlb2.data.splits import Chronological, SubjectDisjoint


@pytest.mark.parametrize(
    "name,sizes,digest",
    [
        (
            "allen_vcn",
            {"train": 46, "val": 6, "test": 6},
            "1235a314f0158b24cac54315b744b0456b2af97a865e32b808a0c6f2c4a60bf3",
        ),
        (
            "ibl_bwb",
            {"pretrain": 423, "eval": 29},
            "2e49be97b168c439516d08fceaf5fe17e9c3aec9c1f97a77276f8faac85434ae",
        ),
    ],
)
def test_reviewed_session_ranks(name, sizes, digest):
    table = catalog(name)
    groups = session_splits(table)
    assert {k: len(v) for k, v in groups.items()} == sizes
    subjects = {}
    for group, ids in groups.items():
        for sid in ids:
            session = table.sessions[sid]
            assert subjects.setdefault(session.subject_id, group) == group
            if name == "ibl_bwb":
                assert group == session.source_group
    # Pin every assignment and rank from the reviewed roster, including tiny/small.
    rows = "".join(f"{k},{sid}\n" for k in sorted(groups) for sid in groups[k])
    assert hashlib.sha256(rows.encode()).hexdigest() == digest


def test_allen_stratification():
    table = catalog("allen_vcn")
    groups = session_splits(table)
    for group in ("val", "test"):
        assert Counter(table.sessions[s].protocol for s in groups[group]) == {
            "brain_observatory_1.1": 3,
            "functional_connectivity": 3,
        }
    recipe = SubjectDisjoint(
        strategy="subject_disjoint", seed=7, fractions=(0.6, 0.2, 0.2)
    )
    custom = session_splits(table, recipe)
    assert len(custom["train"]) == 34
    assert custom == session_splits(table, recipe)
    assert custom != session_splits(table, recipe.model_copy(update={"seed": 8}))


def test_chronological_whole_sessions():
    table = catalog("ibl_bwb")
    recipe = Chronological(strategy="chronological", fractions=(0.6, 0.2, 0.2))
    groups = session_splits(table, recipe)
    latest = {}
    seen = set()
    for group in ("train", "val", "test"):
        for sid in groups[group]:
            row = table.sessions[sid]
            if row.subject_id in latest:
                assert latest[row.subject_id] < row.recorded_on
            latest[row.subject_id] = row.recorded_on
            assert sid not in seen
            seen.add(sid)
    assert seen == table.sessions.keys()
    with pytest.raises(ValueError, match="repeated sessions"):
        session_splits(catalog("allen_vcn"), recipe)
