"""Check the released recording inventory without downloading any data."""

from collections import Counter
from dataclasses import replace

import pytest

from nlb2.data import catalog
from nlb2.data.transfer import _paths


@pytest.mark.parametrize(
    "name,count,size",
    [
        ("allen_vcn", 58, 144965967784),
        ("ibl_bwb", 452, 141860656706),
    ],
)
def test_catalog(name, count, size, tmp_path):
    table = catalog(name)
    files = table.files(table.sessions)
    assert len(files) == len(_paths(files, tmp_path)) == count
    assert len({f.key.casefold() for f in files}) == count
    assert sum(f.size for f in files) == size
    assert not list(tmp_path.iterdir())


def test_session_lookup():
    table = catalog("allen_vcn")
    ids = ["757216464", "715093703"]
    assert table.sessions[ids[0]].subject_id == "733457989"
    assert table.sessions[ids[0]].protocol == "brain_observatory_1.1"
    assert table.files(ids) == [table.sessions[sid].file for sid in ids]
    with pytest.raises(ValueError, match="Unknown catalog"):
        catalog("../allen_vcn")
    with pytest.raises(TypeError):
        table.files(ids[0])
    for invalid in (ids * 2, ["missing"]):
        with pytest.raises(ValueError):
            table.files(invalid)


@pytest.mark.parametrize("name", ["allen_vcn", "ibl_bwb"])
def test_round_robin(name):
    table = catalog(name)
    ids = table.ordered_ids(42)
    reversed_table = replace(table, sessions=dict(reversed(table.sessions.items())))
    assert ids == reversed_table.ordered_ids(42)
    assert ids != table.ordered_ids(0)
    assert len(ids) == len(table.sessions) and set(ids) == set(table.sessions)

    remaining = Counter(row.subject_id for row in table.sessions.values())
    subjects = [table.sessions[sid].subject_id for sid in ids]
    order = list(dict.fromkeys(subjects))
    while order:
        assert subjects[: len(order)] == order
        subjects = subjects[len(order) :]
        remaining.subtract(order)
        order = [s for s in order if remaining[s]]
    assert not subjects


def test_bwb_preserves_published_metadata():
    table = catalog("ibl_bwb")
    assert Counter(row.source_group for row in table.sessions.values()) == {
        "pretrain": 423,
        "eval": 29,
    }
