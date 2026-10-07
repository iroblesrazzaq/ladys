# Chen et al. 2024 (DANDI 000363) layout

The inventory notebook (`tutorials/chen_inventory.ipynb`) reads small extracted tables
from `data/chen2024/tables/` (git-ignored). The dandiset behind them is 65.7 TB, almost all
raw voltage and per-trial face video, so the tables are built on a machine with disk from
copies of the NWBs without those two, and copied here.

## Build the tables

```bash
python -m venv .venv && .venv/bin/pip install h5py remfile numpy pandas pyarrow
mkdir -p chen2024/{src,data} && cd chen2024/src
cp /path/to/ladys/data/chen2024/chen_{download,extract}.py .
# asset list of dandiset 000363, version 0.231012.2129 (174 NWBs)
python -c "
import json, urllib.request
url, assets = 'https://api.dandiarchive.org/api/dandisets/000363/versions/0.231012.2129/assets/?page_size=1000', []
while url:
    d = json.load(urllib.request.urlopen(url)); assets += d['results']; url = d['next']
json.dump(assets, open('chen_assets.json', 'w'))"
curl -s -o ccf_ontology.json http://api.brain-map.org/api/v2/structure_graph_download/1.json
../.venv/bin/python chen_download.py            # ../data/nwb_slim/<session>.h5, 33 GB in total
../.venv/bin/python chen_download.py --reverse  # optional second run from the other end, to go faster
../.venv/bin/python chen_extract.py --workers 16
```

On HAL this lives in `~/ismael/chen2024/` (`data/nwb_slim/`, `src/`, `tables/`, `.venv/`).

- `chen_download.py`: copies each NWB's HDF5 tree over HTTP range requests, except the `data`
  arrays of ElectricalSeries (raw voltage) and ImageSeries (face video). Their shape, dtype and
  nominal size are kept as group attributes and in `<session>.skipped.json`. Object references
  become path strings, so the copies are plain HDF5, not valid NWB. Finished files are skipped,
  so it can be rerun after a failure.
- `chen_extract.py`: writes `sessions`, `probes`, `units` (all sorted units with QC class and CCF
  annotation), `trials` and `electrodes` parquet tables and `raster.npz` (30 s of good units from
  the median-good-units session, with task events and licks).

Things to know about the release:

- Spikes are stored only inside trials; the ~2 s between trials has none.
- 5 sessions (0.1–0.3 GB assets) have no raw voltage or video. In 4 of them, and in the full-size
  `sub-441666_ses-20190513T144253`, the spikes stop long before the last trial.
- `sub-440958_ses-20190216T162508` stores its QC class and CCF names as NaN (0 good units), and
  its 4 probes have no electrode CCF positions.
- Electrode `x / y / z` are CCF µm: x = left-right (high = left), y = dorsal-ventral,
  z = anterior-posterior.

```
data/chen2024/tables/sessions.parquet
data/chen2024/tables/probes.parquet
data/chen2024/tables/units.parquet
data/chen2024/tables/trials.parquet
data/chen2024/tables/electrodes.parquet
data/chen2024/tables/raster.npz
```

The probe figure (`tutorials/figures/chen_probes.png`) is rendered with brainrender from
`electrodes.parquet`, outside the notebook.
