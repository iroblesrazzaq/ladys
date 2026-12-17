"""Check the released recording inventory without downloading any data."""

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
