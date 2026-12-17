"""Live S3 checks. Each recording requires an explicit opt-in and a fresh cache."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.request import Request, urlopen

import h5py
import pytest

from nlb2_data import plan
from nlb2_data.transfer import IntegrityError, fetch, verify


@pytest.fixture
def fresh_cache():
    # Never mutate a user's recordings, and don't retain GB in pytest's tmp_path.
    with TemporaryDirectory(prefix="nlb2-live-") as tmp:
        yield Path(tmp)


@pytest.mark.skipif(
    os.getenv("NLB2_LIVE_ALLEN") != "1", reason="Opt in to a 3.04 GB Allen download"
)
def test_allen_cold_download(fresh_cache):
    options = {"cache": fresh_cache, "max_bytes": 3_040_000_000}
    [(path, transferred)] = fetch("allen_vcn", "tiny", **options)
    assert transferred == path.stat().st_size == 3_039_748_856
    assert not list(fresh_cache.rglob("*.part"))
    with h5py.File(path, "r") as nwb:
        assert nwb["identifier"].asstr()[()] == "757216464"
        assert len(nwb["units/id"]) == 2812
        assert len(nwb["intervals/flashes_presentations/start_time"]) == 150
    with patch(
        "nlb2_data.transfer.urlopen",
        side_effect=AssertionError("unexpected network access"),
    ):
        hashes = verify("allen_vcn", "tiny", **options)[path]
        assert hashes["md5"] == "5bd8fe25fc047e64c2ca62927b87f443"
        assert fetch("allen_vcn", "tiny", **options) == [(path, 0)]
    print(f"Allen {path.name} {transferred:,} bytes {hashes}")


@pytest.mark.skipif(
    os.getenv("NLB2_LIVE_BWB") != "1", reason="Opt in to BWB resume and repair (~35 MB)"
)
def test_bwb_resume_and_repair(fresh_cache):
    options = {"cache": fresh_cache, "max_bytes": 18_000_000}
    selection = plan("ibl_bwb", "tiny", max_bytes=options["max_bytes"])
    [asset] = selection["assets"]
    bucket, key = asset["uri"].removeprefix("s3://").split("/", 1)
    path = fresh_cache / selection["directory"] / key
    path.parent.mkdir(parents=True)
    partial = path.with_name(f"{path.name}.{asset['etag']}.part")
    prefix = 1024 * 1024
    request = Request(
        f"https://{bucket}.s3.amazonaws.com/{key}",
        headers={"Range": f"bytes=0-{prefix - 1}"},
    )
    with urlopen(request, timeout=90) as response:
        assert response.status == 206
        assert partial.write_bytes(response.read()) == prefix

    # Observe the real HTTP call made by the downloader, including its resume offset.
    with patch("nlb2_data.transfer.urlopen", wraps=urlopen) as requests:
        [(result, transferred)] = fetch("ibl_bwb", "tiny", **options)
        assert (
            requests.call_args_list[0].args[0].get_header("Range") == f"bytes={prefix}-"
        )
    assert result == path and not partial.exists()
    assert transferred == selection["bytes"] - prefix
    original = verify("ibl_bwb", "tiny", **options)[path]
    assert original["md5"] == "c82a7eb4e85e5d68e356a20b2d422f00"
    with path.open("r+b") as stream:
        byte = stream.read(1)
        stream.seek(0)
        stream.write(bytes([byte[0] ^ 1]))
    with pytest.raises(IntegrityError, match="checksum"):
        verify("ibl_bwb", "tiny", **options)
    assert fetch("ibl_bwb", "tiny", repair=True, **options) == [
        (path, selection["bytes"])
    ]
    assert verify("ibl_bwb", "tiny", **options)[path] == original
    print(f"BWB {path.name} resumed at {prefix:,} bytes and repaired {original}")
