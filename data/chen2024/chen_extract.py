"""Extract small inventory tables from the slim Chen et al. 2024 NWBs (DANDI 000363, made by chen_download.py).

Reads ../data/nwb_slim/*.h5 (+ .skipped.json) and writes, to ../tables:
    sessions.parquet   one row per session (subject, probes, units, trials, length, licks, tracking, sizes)
    probes.parquet     one row per probe (target from the NWB location string, units, CCF extent)
    units.parquet      one row per sorted unit (QC class, CCF name/acronym/division, rate, spikes, CCF position)
    trials.parquet     one row per trial (instruction, outcome, early lick, photostim, task, times)
    electrodes.parquet one row per recording site (probe, position on the shank, CCF position)
    raster.npz         30 s of good-unit spikes from the median-good-units session, with task events and licks

Electrode x / y / z are CCF µm: x = left-right (high = left, e.g. left ALM ~6,500, right ALM ~4,700), y = dorsal-
ventral, z = anterior-posterior. Each unit takes the position of its first (peak) electrode.
    python chen_extract.py [--workers 16]
"""
import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

SLIM, OUT = Path("../data/nwb_slim"), Path("../tables")
RASTER_LEN = 30.0
DIVS = ["Isocortex", "OLF", "HPF", "CTXsp", "CNU", "TH", "HY", "MB", "HB", "CB"]
EVENTS = ["presample_start_times", "sample_start_times", "delay_start_times", "go_start_times",
          "trialend_start_times", "photostim_start_times", "left_lick_times", "right_lick_times"]

nodes = {}
def walk(n):
    nodes[n["id"]] = n
    for c in n["children"]:
        walk(c)
walk(json.load(open("ccf_ontology.json"))["msg"][0])
by_name = {n["name"].lower(): n for n in nodes.values()}


def ccf(name):
    """CCF acronym, region (layers merged into their parent) and major division of an annotation name."""
    n = by_name.get(name.lower())
    if n is None:
        return "", "", ""
    r = n
    while re.search(r"layer|stratum", r["name"], re.I) and nodes.get(r["parent_structure_id"]):
        r = nodes[r["parent_structure_id"]]
    a = n
    while a is not None and a["acronym"] not in DIVS:
        a = nodes.get(a["parent_structure_id"])
    return n["acronym"], r["acronym"], a["acronym"] if a else ""


def dec(x):
    x = x[()]
    return x.astype(str) if x.dtype.kind in "SO" else x


def dec_str(x):
    """String column; one session stores its unlabelled QC class and CCF name as float NaN."""
    v = dec(x)
    return v if v.dtype.kind == "U" else np.full(len(v), "", object)


def ragged(f, name):
    idx = f[f"{name}_index"][()]
    return f[name], np.concatenate([[0], idx])


def one(path):
    stem = path.stem
    sk = json.load(open(path.with_suffix(".skipped.json")))
    with h5py.File(path, "r") as f:
        u, e = f["units"], f["general/extracellular_ephys/electrodes"]
        st, sidx = ragged(u, "spike_times")
        st = st[()]
        el, eidx = ragged(u, "electrodes")
        el = el[()][eidx[:-1]]  # first electrode of each unit
        group = np.array([g.rsplit("/", 1)[-1] for g in dec(u["electrode_group"])])
        n = np.diff(sidx)
        t0, t1 = float(st.min()), float(st.max())
        cls, anno = dec_str(u["classification"]), dec_str(u["anno_name"])
        lab = {a: ccf(a) for a in set(anno)}
        units = pd.DataFrame({
            "session": stem, "probe": group, "unit": dec(u["id"]), "classification": cls, "anno_name": anno,
            "acronym": [lab[a][0] for a in anno], "region": [lab[a][1] for a in anno],
            "division": [lab[a][2] for a in anno], "avg_firing_rate": dec(u["avg_firing_rate"]),
            "presence_ratio": dec(u["presence_ratio"]), "amplitude_cutoff": dec(u["amplitude_cutoff"]),
            "isi_violation": dec(u["isi_violation"]), "n_spikes": n, "rate_hz": n / (t1 - t0),
            "ccf_lr_um": e["x"][()][el], "ccf_dv_um": e["y"][()][el], "ccf_ap_um": e["z"][()][el]})
        good = units.classification.eq("good").to_numpy()

        t = f["intervals/trials"]
        nt = t["id"].shape[0]
        trials = pd.DataFrame({k: dec(t[k]) for k in t if isinstance(t[k], h5py.Dataset) and t[k].shape == (nt,)})
        trials.insert(0, "session", stem)

        electrodes = pd.DataFrame({"session": stem, "probe": dec(e["group_name"]), "electrode": dec(e["electrode"]),
                                   **{k: e[k][()] for k in ("rel_x", "rel_y", "x", "y", "z")}})
        egs = f["general/extracellular_ephys"]
        probes = []
        for g in sorted(set(group)):
            loc = json.loads(egs[g].attrs["location"]) if "location" in egs[g].attrs else {}
            m = units.probe == g
            probes.append(dict(session=stem, probe=g, target=loc.get("brain_regions", ""),
                               ap_bregma_um=float(loc.get("ap_location", "nan")),
                               ml_bregma_um=float(loc.get("ml_location", "nan")),
                               depth_um=float(loc.get("depth", "nan")), units=int(m.sum()), good_units=int((m & good).sum()),
                               regions_good=units[m & good].region.replace("", np.nan).nunique()))

        be = f["acquisition/BehavioralEvents"]
        ev = {k: be[k]["timestamps"][()] for k in EVENTS if k in be}
        bts = f["acquisition/BehavioralTimeSeries"] if "BehavioralTimeSeries" in f["acquisition"] else {}
        track = {k: bts[k]["timestamps"].shape[0] for k in bts}
        tts = bts[next(iter(bts))]["timestamps"][()] if len(bts) else np.array([])
        good_spikes = int(n[good].sum())
        beh_bytes = sum(be[k][d].size * be[k][d].dtype.itemsize for k in be for d in be[k]
                        if isinstance(be[k][d], h5py.Dataset))
        beh_bytes += sum(bts[k][d].size * bts[k][d].dtype.itemsize for k in bts for d in ("data", "timestamps"))
        trial_bytes = sum(t[k].size * t[k].dtype.itemsize for k in t if isinstance(t[k], h5py.Dataset))
        skipped = pd.DataFrame(sk["skipped"])
        is_es = skipped.path.str.contains("ElectricalSeries") if len(skipped) else pd.Series(dtype=bool)
        sess = dict(
            session=stem, subject=stem.split("_")[0].removeprefix("sub-"), date=stem.split("_ses-")[1][:8],
            dandi_path=sk["path"], probes=len(probes), units=len(units), good_units=int(good.sum()), trials=nt,
            task=", ".join(sorted(set(trials.get("task", [])))), spikes=int(n.sum()), good_spikes=good_spikes,
            t_first=t0, t_last=t1, length_min=(t1 - t0) / 60,
            left_licks=len(ev.get("left_lick_times", [])), right_licks=len(ev.get("right_lick_times", [])),
            photostim_events=len(ev.get("photostim_start_times", [])),
            tracking_series=", ".join(sorted(track)), tracking_frames=max(track.values(), default=0),
            tracking_hz=float(1 / np.median(np.diff(tts))) if len(tts) > 1 else np.nan,
            source_bytes=sk["size"], slim_bytes=path.stat().st_size,
            raw_ephys_nominal_bytes=int(skipped[is_es].nbytes.sum()) if len(skipped) else 0,
            raw_video_nominal_bytes=int(skipped[~is_es].nbytes.sum()) if len(skipped) else 0,
            raw_video_trials=int((~is_es).sum()) if len(skipped) else 0,
            good_spike_bytes=good_spikes * 8, all_spike_bytes=int(n.sum()) * 8,
            behavior_bytes=int(beh_bytes), trial_bytes=int(trial_bytes))

        raster = None
        if good.any():
            # 30 s starting at the 11th trial's start; good units ordered by probe, then depth (deepest first)
            w0 = float(trials.start_time.iloc[min(10, nt - 1)])
            order = units[good].sort_values(["probe", "ccf_dv_um"], ascending=[True, False]).index.to_numpy()
            times, rows = [], []
            for r, i in enumerate(order):
                s = st[sidx[i]:sidx[i + 1]]
                s = s[(s >= w0) & (s < w0 + RASTER_LEN)] - w0
                times.append(s); rows.append(np.full(len(s), r))
            pb = units.loc[order, "probe"].to_numpy()
            raster = dict(session=stem, t0=w0, length=RASTER_LEN, spike_times=np.concatenate(times),
                          spike_rows=np.concatenate(rows),
                          probe_bounds=np.flatnonzero(np.r_[True, pb[1:] != pb[:-1], True]),
                          probe_names=pb[np.flatnonzero(np.r_[True, pb[1:] != pb[:-1]])],
                          unit_regions=units.loc[order, "region"].to_numpy(),
                          **{k: v[(v >= w0) & (v < w0 + RASTER_LEN)] - w0 for k, v in ev.items()})
    return sess, probes, units, trials, raster, electrodes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    paths = sorted(SLIM.glob("*.h5"))
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(one, paths))
    OUT.mkdir(exist_ok=True)
    s = pd.DataFrame([r[0] for r in res])
    s.to_parquet(OUT / "sessions.parquet")
    pd.DataFrame([p for r in res for p in r[1]]).to_parquet(OUT / "probes.parquet")
    pd.concat([r[2] for r in res], ignore_index=True).to_parquet(OUT / "units.parquet")
    pd.concat([r[3] for r in res], ignore_index=True).to_parquet(OUT / "trials.parquet")
    pd.concat([r[5] for r in res], ignore_index=True).to_parquet(OUT / "electrodes.parquet")
    med = s[s.good_units > 0].sort_values("good_units").session.iloc[(s.good_units > 0).sum() // 2]
    np.savez_compressed(OUT / "raster.npz", **next(r[4] for r in res if r[0]["session"] == med))
    print(f"{len(s)} sessions, {s.subject.nunique()} mice, {s.probes.sum()} probes, {s.units.sum():,} units "
          f"({s.good_units.sum():,} good), {s.trials.sum():,} trials, {s.length_min.sum() / 60:.1f} h; raster {med}")
