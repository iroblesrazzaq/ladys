"""Verified, resumable downloads for public S3 objects with MD5-based ETags."""

import hashlib
import json
import os
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from filelock import FileLock

PART_SIZE = 8 * 1024 * 1024  # Multipart upload size for Allen VCN and IBL BWB.
TRANSIENT = {408, 429, 500, 502, 503, 504}


class IntegrityError(ValueError):
    """The source or cached file differs from the expected metadata."""


@dataclass(frozen=True)
class S3File:
    """One public object, stored under <cache>/<directory>/<key>."""

    bucket: str
    key: str
    size: int
    etag: str
    directory: str

    def __post_init__(self):
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", self.bucket):
            raise ValueError("Expected an S3 bucket name without dots")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.directory):
            raise ValueError("Invalid cache directory")
        if any(
            part in ("", ".", "..") or "\\" in part or ":" in part
            for part in self.key.split("/")
        ):
            raise ValueError("Expected a relative S3 key")
        if self.key.lower().endswith(
            (".part", ".lock", ".checksums.json", ".checksums.json.tmp")
        ):
            raise ValueError("Key conflicts with cache metadata")
        if self.size <= 0 or not re.fullmatch(
            r"[0-9a-f]{32}(-[1-9][0-9]*)?", self.etag
        ):
            raise ValueError("Expected a positive size and an unquoted MD5-based ETag")


def _paths(files, cache):
    root = Path(
        cache or os.environ.get("NLB2_DATA_CACHE") or "~/.cache/nlb2"
    ).expanduser()
    paths = {}
    for file in files:
        path = root / file.directory / file.key
        if paths.setdefault(path, file) != file:
            raise ValueError(f"Conflicting files for {path}")
    return paths


def _receipt(path):
    return path.with_name(path.name + ".checksums.json")


def _check(path, file):
    if not path.is_file() or path.stat().st_size != file.size:
        raise IntegrityError(f"Missing file or wrong size: {path}")
    md5, sha, parts = hashlib.md5(), hashlib.sha256(), hashlib.md5()
    count = 0
    with path.open("rb") as stream:
        while block := stream.read(PART_SIZE):
            md5.update(block)
            sha.update(block)
            parts.update(hashlib.md5(block).digest())
            count += 1
    tag = f"{parts.hexdigest()}-{count}" if "-" in file.etag else md5.hexdigest()
    if tag != file.etag:
        raise IntegrityError(f"Checksum mismatch: {path}")
    return {
        "bytes": file.size,
        "etag": tag,
        "md5": md5.hexdigest(),
        "sha256": sha.hexdigest(),
    }


def _verify(path, file):
    hashes = _check(path, file)
    receipt = _receipt(path)
    if receipt.exists():
        try:
            saved = json.loads(receipt.read_bytes())
        except ValueError as exc:
            raise IntegrityError(f"Unreadable receipt: {receipt}") from exc
        if saved != hashes:
            raise IntegrityError(f"Checksum receipt differs: {receipt}")
    return hashes


def verify(files: Iterable[S3File], *, cache=None) -> dict:
    """Verify cached files offline and return checksums keyed by path."""
    return {path: _verify(path, file) for path, file in _paths(files, cache).items()}


def _request(file, partial, offset):
    url = f"https://{file.bucket}.s3.amazonaws.com/{quote(file.key)}"
    headers = {"If-Match": f'"{file.etag}"'}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with urlopen(Request(url, headers=headers), timeout=90) as response:
        if (
            response.status != (206 if offset else 200)
            or response.headers.get("ETag") != headers["If-Match"]
            or response.headers.get("Content-Length") != str(file.size - offset)
            or (
                offset
                and response.headers.get("Content-Range")
                != f"bytes {offset}-{file.size - 1}/{file.size}"
            )
        ):
            raise IntegrityError(f"Source or range mismatch: {file.key}")
        with partial.open("ab" if offset else "wb") as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
    if partial.stat().st_size != file.size:
        raise IncompleteRead(b"", file.size - partial.stat().st_size)


def _transfer(file, partial, retries):
    for attempt in range(retries + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == file.size:
            return
        try:
            _request(file, partial, offset)
            return
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            if isinstance(exc, HTTPError) and exc.code not in TRANSIENT:
                raise
            if attempt == retries:
                raise OSError(f"Rerun to resume {partial}: {exc}") from exc
            time.sleep(min(2**attempt, 8))


def _ensure(path, file, retries, repair):
    receipt = _receipt(path)
    if path.exists():
        try:
            hashes = _verify(path, file)
        except IntegrityError as exc:
            if not repair:
                raise IntegrityError(f"{exc}. Use repair=True to replace it.") from exc
        else:
            if not receipt.exists():
                _save(receipt, hashes)
            return

    partial = path.with_name(f"{path.name}.{file.etag}.part")
    if partial.exists() and partial.stat().st_size > file.size:
        partial.unlink()
    resumed = partial.exists() and partial.stat().st_size > 0
    while True:
        _transfer(file, partial, retries)
        try:
            hashes = _check(partial, file)
            break
        except IntegrityError:
            partial.unlink()
            if not resumed:
                raise
            resumed = False  # Retry a corrupt prefix once from scratch.
    partial.replace(path)
    _save(receipt, hashes)


def _save(receipt, hashes):
    temp = receipt.with_name(receipt.name + ".tmp")
    temp.write_text(json.dumps(hashes, sort_keys=True) + "\n")
    temp.replace(receipt)


def download(
    files: Iterable[S3File], *, cache=None, max_bytes=None, retries=3, repair=False
) -> list[Path]:
    """Return unique paths in request order. The size cap includes cache hits."""
    paths = _paths(files, cache)
    if retries < 0:
        raise ValueError("Retries must be nonnegative")
    if max_bytes is not None and sum(f.size for f in paths.values()) > max_bytes:
        raise ValueError("Requested files exceed max_bytes")
    for path, file in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock", timeout=0):
            _ensure(path, file, retries, repair)
    return list(paths)
