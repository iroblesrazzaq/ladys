"""One reusable, unfiltered torch_brain file per Allen or IBL recording."""

import hashlib
import json
from dataclasses import replace

from filelock import FileLock
from torch_brain.data import Data

from nlb2.data._catalog import catalog
from nlb2.data.transfer import IntegrityError, _paths, download, verify

from .connectors import CONNECTORS
from .contract import check

PERSISTED = {"ibl_bwb", "allen_vcn"}


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _receipt(path, source):
    stat = path.stat()
    return {"source": source.etag, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _valid(path, meta, source, rehash):
    try:
        saved = json.loads(meta.receipt.read_bytes())
        digest = saved.pop("sha256")
        if rehash and _digest(path) != digest:
            return False
        return saved == _receipt(path, source)
    except (ValueError, OSError, KeyError, TypeError, AttributeError):
        return False


def recording_path(dataset, sid, cache=None, *, keep_raw=False, repair=False, verify_only=False):
    """Fetch or verify a catalog session. Only disposable staging files may be removed."""
    if dataset not in PERSISTED:
        raise ValueError(f"No persisted recording for {dataset}")
    source, = catalog(dataset).files([sid])
    connector = CONNECTORS[dataset]
    key = f"torch_brain/v{connector.VERSION}/{sid}"
    output = replace(source, path=key + ".h5")
    staged = replace(source, path=key + ".source")
    paths = _paths([source, output, staged], cache)
    raw, path, stage = paths
    _, meta = paths[path]
    if verify_only and not path.exists():
        raise IntegrityError(f"Missing recording: {path}")
    if not verify_only:
        path.parent.mkdir(parents=True, exist_ok=True)
        meta.lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(meta.lock)):
        if path.exists() and _valid(path, meta, source, repair or verify_only):
            if keep_raw:
                if verify_only:
                    verify([source], cache=cache)
                else:
                    download([source], cache=cache, repair=repair)
            return path
        if verify_only or (path.exists() and meta.receipt.exists() and not repair):
            raise IntegrityError(f"Invalid recording: {path}. Run download --repair.")

        # Reuse existing user data, even when this request does not need to keep raw files.
        request = source if keep_raw or raw.exists() else staged
        src, = download([request], cache=cache, repair=repair)
        data = connector.load([src])
        if data.source.session_id != sid:
            raise ValueError(f"Expected {sid}, found {data.source.session_id}")
        data.source.etag = source.etag
        data.source.key = source.key
        data.source.bucket = source.bucket
        data.save(meta.partial)
        del data
        with Data.load(meta.partial) as restored:
            check(restored, unfiltered=True)
            if restored.source.session_id != sid:
                raise ValueError(f"Invalid converted session for {sid}")
        receipt = {**_receipt(meta.partial, source), "sha256": _digest(meta.partial)}
        meta.temp.write_text(json.dumps(receipt))
        meta.receipt.unlink(missing_ok=True)
        meta.partial.replace(path)
        meta.temp.replace(meta.receipt)
        if src == stage:
            stage.unlink()
        return path
