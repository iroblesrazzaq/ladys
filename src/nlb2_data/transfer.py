"""Verified, resumable downloads for the two pinned public S3 collections."""

import hashlib
import json
import os
import time
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from filelock import FileLock

from . import plan

# Both catalog builds were uploaded in 8 MiB parts. Fail closed for other layouts.
PART_SIZE = 8 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024


class IntegrityError(ValueError):
    """Local data does not match the source manifest or checksum receipt."""


def cache_root(cache=None):
    return Path(
        cache or os.environ.get("NLB2_DATA_CACHE") or "~/.cache/nlb2"
    ).expanduser()


def _checksums(path, asset):
    """Check file content against the pinned multipart digest before reuse."""
    size = int(asset["bytes"])
    if path.stat().st_size != size:
        raise IntegrityError(f"Wrong size: {path}")
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    parts = hashlib.md5(usedforsecurity=False)
    count = 0
    with path.open("rb") as stream:
        while block := stream.read(PART_SIZE):
            md5.update(block)
            sha.update(block)
            parts.update(hashlib.md5(block, usedforsecurity=False).digest())
            count += 1
    etag = f"{parts.hexdigest()}-{count}" if "-" in asset["etag"] else md5.hexdigest()
    if etag != asset["etag"]:
        raise IntegrityError(f"Source checksum mismatch: {path}")
    return {
        "bytes": size,
        "etag": etag,
        "md5": md5.hexdigest(),
        "sha256": sha.hexdigest(),
    }


def _destination(root, asset):
    _, key = asset["uri"].removeprefix("s3://").split("/", 1)
    return root / key


def _receipt(path):
    return path.with_name(path.name + ".checksums.json")


def _save(path, hashes):
    target = _receipt(path)
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(json.dumps(hashes, sort_keys=True) + "\n")
    temp.replace(target)


def _verify(path, asset):
    if not path.is_file():
        raise IntegrityError(f"Missing recording: {path}")
    hashes = _checksums(path, asset)
    receipt = _receipt(path)
    if receipt.exists():
        try:
            saved = json.loads(receipt.read_bytes())
        except ValueError as exc:
            raise IntegrityError(f"Unreadable checksum receipt: {receipt}") from exc
        if hashes != saved:
            raise IntegrityError(f"Checksum receipt differs: {receipt}")
    return hashes


def _request(asset, partial, offset):
    size = int(asset["bytes"])
    bucket, key = asset["uri"].removeprefix("s3://").split("/", 1)
    headers = {"If-Match": f'"{asset["etag"]}"'}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    req = Request(f"https://{bucket}.s3.amazonaws.com/{key}", headers=headers)
    with urlopen(req, timeout=90) as response:
        if (
            response.status != (206 if offset else 200)
            or response.headers.get("ETag") != headers["If-Match"]
            or response.headers.get("Content-Length") != str(size - offset)
            or (
                offset
                and response.headers.get("Content-Range")
                != f"bytes {offset}-{size - 1}/{size}"
            )
        ):
            raise IntegrityError(f"Source or range mismatch for {key}")
        with partial.open("ab" if offset else "wb") as stream:
            while chunk := response.read(CHUNK_SIZE):
                stream.write(chunk)
    if partial.stat().st_size != size:
        raise IncompleteRead(b"", size - partial.stat().st_size)


def _transfer(asset, partial, retries):
    size = int(asset["bytes"])
    for attempt in range(retries + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == size:
            return
        try:
            _request(asset, partial, offset)
            return
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (
                408,
                429,
                500,
                502,
                503,
                504,
            ):
                raise
            if attempt == retries:
                raise OSError(
                    f"Transfer interrupted. Rerun to resume {partial}: {exc}"
                ) from exc
            time.sleep(min(2**attempt, 8))


def _download(asset, root, *, retries=3, repair=False):
    if retries < 0:
        raise ValueError("Retries must be nonnegative")
    path = _destination(root, asset)
    path.parent.mkdir(parents=True, exist_ok=True)
    size = int(asset["bytes"])
    with FileLock(str(path) + ".lock", timeout=0):
        if path.exists():
            try:
                hashes = _verify(path, asset)
            except IntegrityError as exc:
                if not repair:
                    raise IntegrityError(
                        f"{exc}. Use fetch --repair to replace it after verification."
                    ) from exc
            else:
                if not _receipt(path).exists():
                    _save(path, hashes)
                return path, 0

        partial = path.with_name(f"{path.name}.{asset['etag']}.part")
        if partial.exists() and partial.stat().st_size > size:
            partial.unlink()
        offset = partial.stat().st_size if partial.exists() else 0
        transferred = 0
        while True:
            _transfer(asset, partial, retries)
            transferred += size - offset
            try:
                hashes = _checksums(partial, asset)
                break
            except IntegrityError:
                # Retry once from scratch if an interrupted prefix is corrupt.
                partial.unlink()
                if not offset:
                    raise
                offset = 0
        partial.replace(path)
        _save(path, hashes)
        return path, transferred


def _paths(selected, cache):
    root = cache_root(cache) / selected["directory"]
    for asset in selected["assets"]:
        yield asset, root


def fetch(
    dataset, subset, *, cache=None, retries=3, repair=False, progress=None, **options
):
    """Fetch the selection, returning (path, new bytes) pairs in plan order."""
    selected = plan(dataset, subset, **options)
    results = []
    for asset, root in _paths(selected, cache):
        if progress:
            progress(asset)
        results.append(_download(asset, root, retries=retries, repair=repair))
    return results


def verify(dataset, subset, *, cache=None, **options):
    """Check every selected recording offline without modifying the cache."""
    selected = plan(dataset, subset, **options)
    results = {}
    failures = []
    for asset, root in _paths(selected, cache):
        path = _destination(root, asset)
        try:
            results[path] = _verify(path, asset)
        except (IntegrityError, OSError) as exc:
            failures.append(str(exc))
    if failures:
        raise IntegrityError("\n".join(failures))
    return results
