"""Extract small inventory tables from the Steinmetz et al. 2019 release (figshare 9598406).

Reads ../data/sessions/<mouse>_<date>/ (the ALF .npy / .tsv files of each session) and writes, to ../tables:
    sessions.parquet   one row per session (probes, units, spikes, trials, recording / task length, behaviour sampling)
    probes.parquet     one row per probe (name, raw file, insertion, channels, units)
    units.parquet      one row per cluster (phy annotation, depth, peak channel with its CCF position and label, region
                       with layers merged, major division, spikes and rate over the session and over the task)
    channels.parquet   one row per recorded channel (probe, site, position on the probe, CCF position and label)
    trials.parquet     one row per task trial (contrasts, event times, choice, feedback, included, repNum)
    epochs.parquet     session timeline: task, sparse noise, passive replay, spontaneous intervals
    files.parquet      every ALF file of every session with its dtype, shape and in-memory bytes
    raster.npz         30 s of good units from the median-good-units session inside the task, with task events,
                       wheel position, face motion energy and licks
    release_files.csv  every file of figshare 9598406 (spikes + behaviour), 9702302 (videos) and 9727895 (LFP), and of
                       the two repackagings (ONE 9974357, NWB 11274968), with its size

clusters.peakChannel is 1-based and counts the channels of all probes of a session (rows of channels.*); that row gives
the unit's CCF position and label. Good units are _phy_annotation >= 2 (data wiki). spikes.clusters is a 0-based row
into clusters.*. .timestamps files are (n, 2) [sample, time] pairs, linearly interpolated.
"""
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

D, OUT = Path("../data/sessions"), Path("../tables")
RASTER_TRIAL, RASTER_LEN = 10, 30.0  # raster starts 1 s before this trial's stimulus
WHEEL_MM = 2 * np.pi * 31 / 1440  # mm of wheel surface per encoder tick (wiki: radius 31 mm, 1440 ticks / rev)
FIGSHARE = {"spikes_behaviour": (9598406, True), "videos": (9702302, True), "lfp": (9727895, True),
            "one_repackaging": (9974357, False), "nwb_repackaging": (11274968, False)}  # (article, counted in RAW)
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


def ts_times(ts, n):
    """Times of samples 0..n-1 from an (m, 2) [sample, time] timestamps array."""
    return np.interp(np.arange(n), ts[:, 0], ts[:, 1])


def rate(ts):
    return (ts[-1, 0] - ts[0, 0]) / (ts[-1, 1] - ts[0, 1])


sessions, probes, units, channels, trials, epochs, files, keep = [], [], [], [], [], [], [], {}
for sd in sorted(p for p in D.iterdir() if p.is_dir()):
    s = sd.name
    mouse, date = s.split("_")
    L = lambda f: np.load(sd / f"{f}.npy")
    for f in sorted(sd.iterdir()):
        if f.suffix == ".npy":
            a = np.load(f, mmap_mode="r")
            files.append(dict(session=s, file=f.name, dtype=str(a.dtype), shape=str(a.shape), nbytes=a.nbytes,
                              disk_bytes=f.stat().st_size))
        else:
            files.append(dict(session=s, file=f.name, dtype="tsv", shape="", nbytes=f.stat().st_size,
                              disk_bytes=f.stat().st_size))

    # channels
    loc = pd.read_csv(sd / "channels.brainLocation.tsv", sep="\t")
    chp, pos = L("channels.probe").ravel().astype(int), L("channels.sitePositions")
    lab = {a: region_div(a) for a in loc.allen_ontology.unique()}
    ch = pd.DataFrame({"session": s, "probe": chp, "channel": np.arange(len(chp)), "site": L("channels.site").ravel(),
                       "raw_row": L("channels.rawRow").ravel(), "x_um": pos[:, 0], "y_um": pos[:, 1],
                       "ccf_ap_um": loc.ccf_ap, "ccf_dv_um": loc.ccf_dv, "ccf_lr_um": loc.ccf_lr,
                       "acronym": loc.allen_ontology.astype(str),
                       "region": loc.allen_ontology.map(lambda a: lab[a][0]),
                       "division": loc.allen_ontology.map(lambda a: lab[a][1])})
    channels.append(ch)

    # trials and session epochs
    iv = L("trials.intervals")
    tr = pd.DataFrame({"session": s, "trial": np.arange(len(iv)), "start_time": iv[:, 0], "stop_time": iv[:, 1],
                       "contrast_left": L("trials.visualStim_contrastLeft").ravel(),
                       "contrast_right": L("trials.visualStim_contrastRight").ravel(),
                       "stim_time": L("trials.visualStim_times").ravel(), "go_cue_time": L("trials.goCue_times").ravel(),
                       "response_time": L("trials.response_times").ravel(),
                       "choice": L("trials.response_choice").ravel().astype(int),
                       "feedback_type": L("trials.feedbackType").ravel().astype(int),
                       "feedback_time": L("trials.feedback_times").ravel(),
                       "included": L("trials.included").ravel().astype(bool), "rep_num": L("trials.repNum").ravel().astype(int)})
    trials.append(tr)
    task0, task1 = iv[:, 0].min(), iv[:, 1].max()
    ep = [("task", task0, task1)] + [("spontaneous", a, b) for a, b in L("spontaneous.intervals")]
    sn = L("sparseNoise.times").ravel()
    ep.append(("sparse noise", sn.min(), sn.max()))
    passive = {k: L(f"{k}.times").ravel() for k in ["passiveVisual", "passiveBeeps", "passiveValveClick", "passiveWhiteNoise"]}
    pt = np.concatenate(list(passive.values()))
    ep.append(("passive replay", np.nanmin(pt), np.nanmax(pt)))
    epochs += [dict(session=s, epoch=e, start=a, end=b) for e, a, b in ep]

    # units
    st, sc = L("spikes.times").ravel(), L("spikes.clusters").ravel()
    ann, cp = L("clusters._phy_annotation").ravel().astype(int), L("clusters.probes").ravel().astype(int)
    pk = L("clusters.peakChannel").ravel().astype(int) - 1
    assert sc.max() < len(ann) and (chp[pk] == cp).all(), s
    t0, t1 = st.min(), st.max()
    n = np.bincount(sc, minlength=len(ann))
    nt = np.bincount(sc[(st >= task0) & (st <= task1)], minlength=len(ann))
    u = pd.DataFrame({"session": s, "probe": cp, "cluster": np.arange(len(ann)), "original_id": L("clusters.originalIDs").ravel(),
                      "annotation": ann, "good": ann >= 2, "depth_um": L("clusters.depths").ravel(), "peak_channel": pk,
                      "waveform_duration": L("clusters.waveformDuration").ravel(), "n_spikes": n, "rate_hz": n / (t1 - t0),
                      "n_spikes_task": nt, "rate_task_hz": nt / (task1 - task0)})
    u = u.join(ch.set_index("channel")[["site", "ccf_ap_um", "ccf_dv_um", "ccf_lr_um", "acronym", "region", "division"]],
               on="peak_channel")
    units.append(u)
    good = ann >= 2
    gsp = int(n[good].sum())

    # probes
    raw = pd.read_csv(sd / "probes.rawFilename.tsv", sep="\t").rawFilename
    ins = pd.read_csv(sd / "probes.insertion.tsv", sep="\t")
    desc = pd.read_csv(sd / "probes.description.tsv", sep="\t").description
    for k in range(len(raw)):
        uk, ck = u[u.probe == k], ch[ch.probe == k]
        regs = uk[uk.good & (uk.region != "")].region.value_counts()
        probes.append(dict(session=s, probe=k, probe_name=re.match(rf"{s}_(.+?)_g\d", raw[k]).group(1),
                           raw_filename=raw[k], description=desc[k], **ins.iloc[k].to_dict(), channels=len(ck),
                           channels_in_brain=int((ck.acronym != "root").sum()), units=len(uk), good_units=int(uk.good.sum()),
                           top_regions=", ".join(f"{r} {c}" for r, c in regs.head(5).items())))

    # behaviour sampling
    face_ts, eye_ts = L("face.timestamps"), L("eye.timestamps")
    sessions.append(dict(
        session=s, mouse=mouse, date=date, probes=len(raw), channels=len(ch), units=len(ann), good_units=int(good.sum()),
        good_in_brain=int((good & (u.acronym != "root").to_numpy()).sum()), mua_units=int((ann == 1).sum()),
        spikes=len(st), good_spikes=gsp, t_first=t0, t_last=t1, length_min=(t1 - t0) / 60,
        task_start=task0, task_end=task1, task_min=(task1 - task0) / 60, trials=len(tr), included=int(tr.included.sum()),
        spont_min=sum(b - a for e, a, b in ep if e == "spontaneous") / 60, sparse_noise=len(sn),
        **{f"{k}_n": int(np.isfinite(v).sum()) for k, v in passive.items()},
        face_frames=len(L("face.motionEnergy")), face_hz=rate(face_ts), eye_frames=len(L("eye.area")), eye_hz=rate(eye_ts),
        has_blink=(sd / "eye.blink.npy").exists(), wheel_samples=len(L("wheel.position")), wheel_hz=rate(L("wheel.timestamps")),
        lick_piezo_hz=rate(L("lickPiezo.timestamps")), licks=len(L("licks.times")), wheel_moves=len(L("wheelMoves.type")),
        good_spike_bytes=gsp * (st.itemsize + sc.itemsize), all_spike_bytes=len(st) * (st.itemsize + sc.itemsize)))
    keep[s] = (st, sc, u, ch)
    print(f"{s}: {len(raw)} probes, {len(ann)} clusters ({good.sum()} good), {len(tr)} trials, "
          f"{(t1 - t0) / 60:.1f} min ({(task1 - task0) / 60:.1f} task)", flush=True)

OUT.mkdir(exist_ok=True)
S, U, T = pd.DataFrame(sessions), pd.concat(units, ignore_index=True), pd.concat(trials, ignore_index=True)
S.to_parquet(OUT / "sessions.parquet"); pd.DataFrame(probes).to_parquet(OUT / "probes.parquet")
U.to_parquet(OUT / "units.parquet"); T.to_parquet(OUT / "trials.parquet")
pd.concat(channels, ignore_index=True).to_parquet(OUT / "channels.parquet")
pd.DataFrame(epochs).to_parquet(OUT / "epochs.parquet"); pd.DataFrame(files).to_parquet(OUT / "files.parquet")

# raster: median-good-units session, good units ordered by probe then depth (deepest at the bottom of each band)
s = S.sort_values("good_units").session.iloc[len(S) // 2]
st, sc, u, ch = keep[s]
sd, tr = D / s, T[T.session == s]
w0 = tr.stim_time.iloc[RASTER_TRIAL] - 1.0
g = u[u.good].sort_values(["probe", "depth_um"])
row = np.full(len(u), -1); row[g.cluster.to_numpy()] = np.arange(len(g))
sel = (st >= w0) & (st < w0 + RASTER_LEN) & (row[sc] >= 0)
win = lambda x: x[(x >= w0) & (x < w0 + RASTER_LEN)] - w0
tw = tr[(tr.stop_time >= w0) & (tr.start_time < w0 + RASTER_LEN)]
wp = np.load(sd / "wheel.position.npy").ravel()
wt = ts_times(np.load(sd / "wheel.timestamps.npy"), len(wp))
wsel = np.flatnonzero((wt >= w0) & (wt < w0 + RASTER_LEN))[::25]
me = np.load(sd / "face.motionEnergy.npy").ravel()
mt = ts_times(np.load(sd / "face.timestamps.npy"), len(me))
msel = (mt >= w0) & (mt < w0 + RASTER_LEN)
np.savez_compressed(
    OUT / "raster.npz", session=s, t0=w0, length=RASTER_LEN, spike_times=st[sel] - w0, spike_rows=row[sc[sel]],
    probe_bounds=np.r_[0, np.cumsum(g.groupby("probe").size().reindex(range(u.probe.max() + 1), fill_value=0))],
    probe_names=np.array([p["probe_name"] for p in probes if p["session"] == s]), unit_regions=g.region.to_numpy().astype(str),
    **{f"trial_{c}": tw[c].to_numpy() - (w0 if c.endswith("time") else 0)
       for c in ["start_time", "stop_time", "stim_time", "go_cue_time", "response_time", "feedback_time"]},
    trial_contrast_left=tw.contrast_left.to_numpy(), trial_contrast_right=tw.contrast_right.to_numpy(),
    trial_choice=tw.choice.to_numpy(), trial_feedback=tw.feedback_type.to_numpy(),
    wheel_times=wt[wsel] - w0, wheel_mm=(wp[wsel] - wp[wsel][0]) * WHEEL_MM, face_times=mt[msel] - w0,
    face_motion=me[msel], lick_times=win(np.load(sd / "licks.times.npy").ravel()))

# release file list with sizes
rel = []
for item, (aid, counted) in FIGSHARE.items():
    d = json.load(urllib.request.urlopen(f"https://api.figshare.com/v2/articles/{aid}"))
    rel += [dict(item=item, article=aid, counted_in_raw=counted, license=d["license"]["name"], name=f["name"],
                 size_bytes=f["size"]) for f in d["files"]]
rel = pd.DataFrame(rel)
rel.to_csv(OUT / "release_files.csv", index=False)

print(S[["session", "probes", "units", "good_units", "trials", "length_min", "task_min"]].to_string(index=False))
print(f"good {S.good_units.sum():,} (in brain {S.good_in_brain.sum():,}), all {S.units.sum():,}, probes {len(probes)}, "
      f"mean good / session {S.good_units.mean():.0f}; raster {s} {w0:.0f}-{w0 + RASTER_LEN:.0f} s, {sel.sum():,} spikes")
print(rel.groupby(["item", "counted_in_raw"]).size_bytes.agg(["count", "sum"]))
