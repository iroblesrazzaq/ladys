# Steinmetz et al. 2019 (figshare 9598406) layout

The inventory notebook (`tutorials/steinmetz_inventory.ipynb`) reads small extracted tables
from `data/steinmetz2019/tables/` (git-ignored). They are built on a machine with disk from the
spikes + behaviour release (8.9 GB zip, 16 GB unpacked), then copied here. The face / eye videos
(figshare 9702302, 253 GB) and LFP (figshare 9727895, 577 GB) are only listed, not downloaded.

## Build the tables

```bash
python -m venv .venv && .venv/bin/pip install numpy pandas pyarrow
mkdir -p steinmetz2019/{src,data} && cd steinmetz2019/data
curl -sL -o spikeAndBehavioralData.zip https://ndownloader.figshare.com/files/17387882
md5sum spikeAndBehavioralData.zip   # e7b684888dfdc350e5b6a4baf04221e0
# the zip holds allData.tar, which holds one tar per session
unzip -p spikeAndBehavioralData.zip | tar x && ls *.tar > tars.txt && mkdir -p sessions
for t in $(cat tars.txt); do mkdir -p sessions/${t%.tar} && tar xf $t -C sessions/${t%.tar} && rm $t; done
cd ../src && cp /path/to/ladys/data/steinmetz2019/steinmetz_extract.py .
curl -s -o ccf_ontology.json http://api.brain-map.org/api/v2/structure_graph_download/1.json
../.venv/bin/python steinmetz_extract.py > extract.log   # ~3 min; lists the figshare items over the API
```

On HAL this lives in `~/ismael/steinmetz2019/` (`data/sessions/<mouse>_<date>/`, `src/`, `tables/`),
run with the `~/ismael/chen2024/.venv` python.

- `steinmetz_extract.py`: writes `sessions`, `probes`, `units` (every cluster with its phy
  annotation and the CCF label of its peak channel), `channels`, `trials`, `epochs` (task, sparse
  noise, passive replay and spontaneous intervals), `files` (every ALF file with its in-memory size)
  parquet tables, `raster.npz` (30 s of good units from the median-good-units session, with task
  events, wheel, face motion and licks) and `release_files.csv` (file sizes of the three figshare
  items and the two repackagings).

Things to know about the release:

- Good units are `_phy_annotation` ≥ 2 (2 = good, 3 = unsorted; 1 = multi-unit). Noise clusters
  were removed before release.
- `clusters.peakChannel` is 1-based and indexes the channels of all of a session's probes;
  `spikes.clusters` is a 0-based row into `clusters.*`.
- `channels.brainLocation` `ccf_lr` follows the allenCCF toolbox: high = right. All probes are in
  the left hemisphere. brainrender uses high = left, so the probe figure plots `11400 - ccf_lr`.
- `.timestamps.npy` files are (n, 2) [sample index, time] pairs; the wheel is sampled at 2.5 kHz.
- `trials.included` applies the paper's disengagement rule, not its reaction-time rule.
- `eye.blink` exists in only 2 sessions; `Moniz_2017-05-15` stores its passive valve-click times
  as NaN.

```
data/steinmetz2019/tables/sessions.parquet
data/steinmetz2019/tables/probes.parquet
data/steinmetz2019/tables/units.parquet
data/steinmetz2019/tables/channels.parquet
data/steinmetz2019/tables/trials.parquet
data/steinmetz2019/tables/epochs.parquet
data/steinmetz2019/tables/files.parquet
data/steinmetz2019/tables/raster.npz
data/steinmetz2019/tables/release_files.csv
```

The probe figure (`tutorials/figures/steinmetz_probes.png`) is rendered with brainrender from
`channels.parquet`, outside the notebook. `steinmetz_paper_fig1.jpg` is the paper's Fig. 1
(figshare 9598406 `fig1_BehavAndRec.jpg`, CC BY 4.0) and `steinmetz_paper_task.jpg` its panels a–d.
