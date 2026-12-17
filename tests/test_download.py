"""Exercise the public file API against a temporary cache and simulated S3."""

import hashlib
import io
from dataclasses import replace
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest
from filelock import FileLock, Timeout

from nlb2_data import IntegrityError, S3File, download, verify

DATA = b"abcdef"
md5 = hashlib.md5
TAG = md5(md5(b"abc").digest() + md5(b"def").digest()).hexdigest() + "-2"
FILE = S3File("bucket", "folder/a", len(DATA), TAG, "example")


def response(data=DATA, offset=0, tag=TAG):
    stream = io.BytesIO(data)
    stream.status = 206 if offset else 200
    stream.headers = {"ETag": f'"{tag}"', "Content-Length": str(6 - offset)}
    if offset:
        stream.headers["Content-Range"] = f"bytes {offset}-5/6"
    return stream


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setenv("NLB2_DATA_CACHE", str(tmp_path))
    monkeypatch.setattr("nlb2_data.transfer.PART_SIZE", 3)
    monkeypatch.setattr("nlb2_data.transfer.time.sleep", Mock())
    get = Mock()
    monkeypatch.setattr("nlb2_data.transfer.urlopen", get)
    return tmp_path / FILE.directory / FILE.key, get


def test_shared_cache_and_offline_verification(source):
    path, get = source
    other = replace(FILE, key="folder/b", etag=md5(DATA).hexdigest())
    get.side_effect = [response(), response(tag=other.etag)]
    assert download([FILE]) == [path]
    assert download([other, FILE, FILE], max_bytes=12) == [path.with_name("b"), path]
    hashes = verify([FILE])[path]
    assert hashes["md5"] == md5(DATA).hexdigest()
    assert hashes["sha256"] == hashlib.sha256(DATA).hexdigest()
    assert get.call_count == 2
    path.with_name("a.checksums.json").write_text("{}")
    with pytest.raises(IntegrityError, match="receipt"):
        verify([FILE])


def test_preflight(source, tmp_path):
    _, get = source
    with pytest.raises(ValueError, match="max_bytes"):
        download([FILE], max_bytes=5)
    with pytest.raises(ValueError, match="Conflicting"):
        download([FILE, replace(FILE, bucket="other")])
    with pytest.raises(IntegrityError):
        verify([FILE], cache=tmp_path / "missing")
    assert not list(tmp_path.iterdir())
    get.assert_not_called()


@pytest.mark.parametrize(
    "key", ["/abs", "../a", "a/../b", "a.lock", "a.checksums.json"]
)
def test_invalid_key(key):
    with pytest.raises(ValueError):
        replace(FILE, key=key)


def test_interruption_and_resume(source):
    path, get = source
    interrupted = response()
    interrupted.read = Mock(side_effect=[b"abc", KeyboardInterrupt])
    get.side_effect = [interrupted, response(b"def", 3)]
    with pytest.raises(KeyboardInterrupt):
        download([FILE])
    assert not path.exists()
    assert download([FILE]) == [path]
    assert get.call_args.args[0].get_header("Range") == "bytes=3-"
    assert get.call_args.args[0].get_header("If-match") == f'"{TAG}"'
    assert path.read_bytes() == DATA


@pytest.mark.parametrize("fault", ["status", "ETag", "Content-Range", "Content-Length"])
def test_reject_invalid_resume(source, fault):
    path, get = source
    bad = response(b"def", 3)
    if fault == "status":
        bad.status = 200
    else:
        bad.headers[fault] = "invalid"
    get.side_effect = [response(b"abc"), bad]
    with pytest.raises(IntegrityError, match="range"):
        download([FILE])
    assert not path.exists()
    assert next(path.parent.glob("*.part")).read_bytes() == b"abc"


def test_corrupt_prefix_restarts_from_zero(source):
    path, get = source
    get.side_effect = [response(b"xxx"), response(b"def", 3), response()]
    with pytest.raises(OSError):
        download([FILE], retries=0)
    assert download([FILE]) == [path]
    assert get.call_args.args[0].get_header("Range") is None


def test_repair_keeps_old_file_until_verified(source):
    path, get = source
    path.parent.mkdir(parents=True)
    path.write_bytes(b"broken")
    with pytest.raises(IntegrityError, match="repair"):
        download([FILE])
    get.assert_not_called()
    get.side_effect = [response(b"badbad"), response()]
    with pytest.raises(IntegrityError):
        download([FILE], repair=True)
    assert path.read_bytes() == b"broken"
    download([FILE], repair=True)
    assert path.read_bytes() == DATA


@pytest.mark.parametrize("code,attempts", [(412, 1), (429, 3), (503, 3)])
def test_retry_budget(source, code, attempts):
    _, get = source
    get.side_effect = HTTPError("url", code, "error", {}, None)
    with pytest.raises(OSError):
        download([FILE], retries=2)
    assert get.call_count == attempts


def test_concurrent_writer(source):
    path, get = source
    path.parent.mkdir(parents=True)
    with FileLock(str(path) + ".lock"), pytest.raises(Timeout):
        download([FILE])
    get.assert_not_called()
