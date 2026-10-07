"""Download every Chen et al. 2024 NWB from DANDI 000363 without its raw voltage and raw video.

Copies each file's HDF5 tree over HTTP range requests into ../data/nwb_slim/<session>.h5, except the data arrays of
ElectricalSeries (raw voltage, int16, ~55-70 GB per probe) and ImageSeries (per-trial face video, ~0.8 GB per trial).
A skipped array's shape, dtype and nominal size are kept as attributes on its group and listed in
../data/nwb_slim/<session>.skipped.json. Soft links are kept; object references (e.g. units/electrode_group) become the
referenced object's path, so the files are plain HDF5 rather than valid NWB.
Usage: python chen_download.py [--reverse] [asset index ...]   (default: all, WORKERS at a time; finished files are
skipped; a second copy run with --reverse works from the end of the list, so two can share the job)
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import remfile

WORKERS = 12
SKIP_TYPES = {"ElectricalSeries", "ImageSeries"}
OUT = Path("../data/nwb_slim")
assets = json.load(open("chen_assets.json"))


def name_of(f, r):
    return f[r].name if r else ""


def attr_value(f, v):
    if isinstance(v, h5py.Reference):
        return name_of(f, v)
    if isinstance(v, np.ndarray) and v.dtype == object and v.size and isinstance(v.flat[0], h5py.Reference):
        return np.array([name_of(f, r) for r in v.flat], dtype=h5py.string_dtype())
    return v


def copy_attrs(f, src, dst):
    for k, v in src.attrs.items():
        dst.attrs[k] = attr_value(f, v)


def copy_dataset(f, d, g, name):
    if d.shape is None:
        g.create_dataset(name, data=h5py.Empty(d.dtype))
        return 0
    dt = d.dtype
    if h5py.check_dtype(ref=dt):  # object references -> paths
        data = np.array([name_of(f, r) for r in d[()].flat], dtype=h5py.string_dtype()).reshape(d.shape)
        dt = h5py.string_dtype()
    elif dt.names and any(h5py.check_dtype(ref=dt.fields[n][0]) for n in dt.names):  # compound with a reference field
        raw = d[()]
        fields = [(n, h5py.string_dtype() if h5py.check_dtype(ref=dt.fields[n][0]) else dt.fields[n][0]) for n in dt.names]
        dt = np.dtype(fields)
        data = np.empty(raw.shape, dtype=dt)
        for n in dt.names:
            data[n] = [name_of(f, r) for r in raw[n].flat] if h5py.check_dtype(ref=d.dtype.fields[n][0]) else raw[n]
    else:
        data = d[()]
    big = d.size * dt.itemsize > 1e6 and d.ndim > 0 and dt.kind in "iufb"
    g.create_dataset(name, data=data, dtype=dt, **({"compression": "gzip", "compression_opts": 4} if big else {}))
    return d.size * d.dtype.itemsize


def copy_group(f, src, dst, skipped):
    copy_attrs(f, src, dst)
    nbytes = 0
    skip_data = src.attrs.get("neurodata_type", b"")
    skip_data = (skip_data.decode() if isinstance(skip_data, bytes) else skip_data) in SKIP_TYPES
    for k in src.keys():
        link = src.get(k, getlink=True)
        if isinstance(link, h5py.SoftLink):
            dst[k] = h5py.SoftLink(link.path)
            continue
        if isinstance(link, h5py.ExternalLink):
            dst[k] = h5py.ExternalLink(link.filename, link.path)
            continue
        o = src[k]
        if isinstance(o, h5py.Group):
            nbytes += copy_group(f, o, dst.create_group(k), skipped)
        elif skip_data and k == "data":
            n = int(o.size) * o.dtype.itemsize
            skipped.append({"path": o.name, "shape": list(o.shape), "dtype": str(o.dtype), "nbytes": n})
            dst.attrs.update({"skipped_data_shape": o.shape, "skipped_data_dtype": str(o.dtype), "skipped_data_nbytes": n})
        else:
            nbytes += copy_dataset(f, o, dst, k)
    return nbytes


def one(i):
    a = assets[i]
    stem = Path(a["path"]).name.split("_behavior")[0].removesuffix(".nwb")
    out = OUT / f"{stem}.h5"
    if out.exists():
        return f"{i} {stem} already done"
    url = f"https://api.dandiarchive.org/api/assets/{a['asset_id']}/download/"
    for attempt in range(3):
        if out.exists():
            return f"{i} {stem} done by the other run"
        t0, part, skipped = time.time(), out.with_suffix(f".h5.part{os.getpid()}"), []
        try:
            with h5py.File(remfile.File(url), "r") as f, h5py.File(part, "w") as g:
                n = copy_group(f, f, g, skipped)
                g.attrs["source_dandi_path"] = a["path"]
                g.attrs["source_asset_id"] = a["asset_id"]
                g.attrs["source_size_bytes"] = a["size"]
            json.dump({"path": a["path"], "size": a["size"], "copied_nbytes": n, "skipped": skipped},
                      open(OUT / f"{stem}.skipped.json", "w"))
            part.rename(out)
            sk = sum(s["nbytes"] for s in skipped)
            return (f"{i} {stem}: copied {n / 1e6:,.0f} MB (file {out.stat().st_size / 1e6:,.0f} MB), skipped "
                    f"{len(skipped)} arrays {sk / 1e9:,.1f} GB, source {a['size'] / 1e9:,.1f} GB, {time.time() - t0:.0f} s")
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            part.unlink(missing_ok=True)
            time.sleep(30 * (attempt + 1))
    return f"{i} {stem} FAILED: {err}"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    args = [a for a in sys.argv[1:] if a != "--reverse"]
    idx = [int(x) for x in args] or list(range(len(assets)))
    if "--reverse" in sys.argv:
        idx = idx[::-1]
    with ProcessPoolExecutor(WORKERS) as ex:
        for fut in as_completed([ex.submit(one, i) for i in idx]):
            print(fut.result(), flush=True)
