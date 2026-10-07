"""Extract small inventory tables from the Stringer et al. 2019 eight-probe release (figshare 7739750).

Reads ../data (spks/, faces/, probeLocations.mat, probeBorders.mat) and writes, to ../tables:
    sessions.parquet   one row per mouse (probes, units, spikes, recording and spontaneous-window length, face video)
    probes.parquet     one row per probe (name, units, spikes, coarse areas from the authors' borders)
    units.parquet      one row per cluster (probe, height, nearest-site CCF label and position, region with layers
                       merged, major division, authors' coarse area, spikes and rate over the whole recording and the
                       spontaneous window)
    sites.parquet      one row per probe site (height, CCF position and label)
    raster.npz         30 s of spikes from the median-units mouse inside its spontaneous window, plus face motion PCs
    release_files.csv  every file in the two figshare items (spikes/behaviour and raw videos) with its size

Spike k of probe k is paired with probeLocations(mouse).probe(k), as in the released ephysLoad.m. The authors'
alignFaces30Hz.m instead uses premap [1 2 7 8 3 4 5 6]; the data could not tell the two apart, so regions carry that
caveat. The spontaneous window runs from tstart (ephysLoad.m) to the last face-video frame.
"""
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

D, OUT = Path("../data"), Path("../tables")
TSTART = {"Krebs": 3811, "Waksman": 3633, "Robbins": 3323}
RASTER_OFFSET, RASTER_LEN = 600.0, 30.0  # raster window starts this far into the spontaneous window
FIGSHARE = {"spikes_behaviour": 7739750, "raw_videos": 8378360}
DIVS = ["Isocortex", "OLF", "HPF", "CTXsp", "CNU", "TH", "HY", "MB", "HB", "CB"]
ONTOLOGY = "http://api.brain-map.org/api/v2/structure_graph_download/1.json"  # Allen mouse CCF structure graph

if not Path("ccf_ontology.json").exists():
    urllib.request.urlretrieve(ONTOLOGY, "ccf_ontology.json")
nodes = {}
def walk(n):
    nodes[n["id"]] = n
    for c in n["children"]:
        walk(c)
walk(json.load(open("ccf_ontology.json"))["msg"][0])
by_acr = {n["acronym"]: n for n in nodes.values()}


def region_div(acr):
    """Region (layers merged into their parent) and major division of a CCF acronym ("" outside DIVS)."""
    n = by_acr.get(acr)
    if n is None:
        return "", ""
    r = n
    while re.search(r"layer|stratum", r["name"], re.I) and nodes.get(r["parent_structure_id"]):
        r = nodes[r["parent_structure_id"]]
    a = n
    while a is not None and a["acronym"] not in DIVS:
        a = nodes.get(a["parent_structure_id"])
    return (r["acronym"], a["acronym"]) if a else ("", "")


def load(p, **kw):
    return sio.loadmat(p, squeeze_me=True, struct_as_record=False, **kw)


locs = load(D / "probeLocations.mat")["probeLocations"]
borders = {b.mouseName: b.borders for b in load(D / "probeBorders.mat")["probeBorders"]}
sessions, probes, units, sites, spikes_by_mouse = [], [], [], [], {}
for loc in locs:
    m = loc.mouseName
    spks = load(D / f"spks/spks{m}_Feb18.mat")["spks"]
    face = load(D / f"faces/{m}_face_proc.mat", variable_names=["times", "motionSVD"])
    tvid, svd = face["times"], face["motionSVD"]
    t0, t1 = TSTART[m], tvid[-1]
    rows = []
    for k, (sp, pr) in enumerate(zip(spks, loc.probe)):
        st, clu = np.asarray(sp.st, float), np.asarray(sp.clu, int)
        ids, n = np.unique(clu, return_counts=True)
        ns = np.bincount(clu[(st >= t0) & (st <= t1)], minlength=ids.max() + 1)[ids]
        h = np.atleast_1d(sp.Wheights)[ids - 1]
        site = np.abs(pr.siteCoords[:, 1][None, :] - h[:, None]).argmin(1)
        coarse = np.full(len(ids), "", object)
        for b in np.atleast_1d(borders[m][k]):
            coarse[(h >= b.lowerBorder) & (h < b.upperBorder)] = b.acronym
        span = st.max() - st.min()
        rows.append(pd.DataFrame({
            "session": m, "probe": k, "probe_name": pr.name, "cluster": ids, "height_um": h, "site": site,
            "acronym": pr.ccfOntology[site].astype(str), "area_coarse": coarse,
            "ccf_ap_um": pr.ccfCoords[site, 0], "ccf_dv_um": pr.ccfCoords[site, 1], "ccf_lr_um": pr.ccfCoords[site, 2],
            "n_spikes": n, "rate_hz": n / span, "n_spikes_spont": ns, "rate_spont_hz": ns / (t1 - t0)}))
        probes.append(dict(session=m, probe=k, probe_name=pr.name, units=len(ids), spikes=len(st),
                           t_first=st.min(), t_last=st.max(),
                           areas_coarse=", ".join(f"{b.acronym} {b.lowerBorder}-{b.upperBorder}"
                                                  for b in np.atleast_1d(borders[m][k]))))
        spikes_by_mouse.setdefault(m, []).append((st, clu, ids, h))
    u = pd.concat(rows)
    lab = {a: region_div(a) for a in u.acronym.unique()}
    u.insert(7, "region", u.acronym.map(lambda a: lab[a][0]))
    u.insert(8, "division", u.acronym.map(lambda a: lab[a][1]))
    units.append(u)
    sites.append(pd.DataFrame({"session": m, "probe": k, "probe_name": pr.name, "site": np.arange(len(pr.ccfCoords)),
                               "height_um": pr.siteCoords[:, 1], "ccf_ap_um": pr.ccfCoords[:, 0],
                               "ccf_dv_um": pr.ccfCoords[:, 1], "ccf_lr_um": pr.ccfCoords[:, 2],
                               "acronym": pr.ccfOntology.astype(str)}) for k, pr in enumerate(loc.probe))
    st_all = np.concatenate([s.st for s in spks])
    sessions.append(dict(session=m, probes=len(spks), units=len(u), spikes=len(st_all),
                         t_first=st_all.min(), t_last=st_all.max(), length_min=(st_all.max() - st_all.min()) / 60,
                         spont_start=t0, spont_end=t1, spont_min=(t1 - t0) / 60,
                         units_with_spont_spikes=int((u.n_spikes_spont > 0).sum()),
                         face_frames=len(tvid), face_t0=tvid[0], face_t1=tvid[-1],
                         face_fps=(len(tvid) - 1) / (tvid[-1] - tvid[0]), face_svd_components=svd.shape[1]))
    print(f"{m}: {len(spks)} probes, {len(u)} units, {len(st_all):,} spikes, recording {sessions[-1]['length_min']:.0f} min, "
          f"spontaneous {sessions[-1]['spont_min']:.1f} min", flush=True)

OUT.mkdir(exist_ok=True)
s, u = pd.DataFrame(sessions), pd.concat(units, ignore_index=True)
s.to_parquet(OUT / "sessions.parquet"); pd.DataFrame(probes).to_parquet(OUT / "probes.parquet")
u.to_parquet(OUT / "units.parquet")
pd.concat([x for g in sites for x in g], ignore_index=True).to_parquet(OUT / "sites.parquet")

# raster: median-units mouse, units ordered by probe then height (top of probe last)
m = s.sort_values("units").session.iloc[len(s) // 2]
w0 = TSTART[m] + RASTER_OFFSET
times, rows, bounds, labels, r = [], [], [0], [], 0
for k, (st, clu, ids, h) in enumerate(spikes_by_mouse[m]):
    order = ids[np.argsort(h)]
    rank = np.zeros(ids.max() + 1, int); rank[order] = np.arange(len(order)) + r
    sel = (st >= w0) & (st < w0 + RASTER_LEN)
    times.append(st[sel] - w0); rows.append(rank[clu[sel]])
    r += len(ids); bounds.append(r)
uu = u[u.session == m]
for k in range(len(bounds) - 1):
    g = uu[uu.probe == k].sort_values("height_um")
    labels.append(g.acronym.to_numpy())
face = load(D / f"faces/{m}_face_proc.mat", variable_names=["times", "motionSVD"])
fsel = (face["times"] >= w0) & (face["times"] < w0 + RASTER_LEN)
np.savez_compressed(OUT / "raster.npz", session=m, t0=w0, length=RASTER_LEN, spike_times=np.concatenate(times),
                    spike_rows=np.concatenate(rows), probe_bounds=np.array(bounds),
                    probe_names=np.array([p["probe_name"] for p in probes if p["session"] == m]),
                    unit_acronyms=np.concatenate(labels), face_times=face["times"][fsel] - w0,
                    face_pcs=face["motionSVD"][fsel, :3])

# release file list with sizes
files = []
for item, aid in FIGSHARE.items():
    d = json.load(urllib.request.urlopen(f"https://api.figshare.com/v2/articles/{aid}"))
    files += [dict(item=item, article=aid, license=d["license"]["name"], name=f["name"], size_bytes=f["size"])
              for f in d["files"]]
pd.DataFrame(files).to_csv(OUT / "release_files.csv", index=False)
print(s.to_string(index=False))
print(f"raster: {m}, {w0:.0f}-{w0 + RASTER_LEN:.0f} s, {len(np.concatenate(times)):,} spikes")
