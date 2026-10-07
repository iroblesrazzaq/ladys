# Stringer et al. 2019 eight-probe layout

The inventory notebook (`tutorials/stringer_inventory.ipynb`) reads small extracted tables
from `data/stringer2019/tables/` (5 MB, git-ignored). The release behind them is 2.1 GB
(spikes + face motion) plus 36.4 GB of raw face videos, so the tables are built on a
machine with disk and copied here.

## Build the tables

```bash
pip install numpy pandas pyarrow scipy
mkdir -p stringer2019/{src,data} && cd stringer2019/data
# figshare 10.25378/janelia.7739750 (CC BY-NC 4.0): spks.zip, faces.zip, probeLocations.mat, probeBorders.mat,
# ephysLoad.m (2.1 GB). Add 8378360 (CC BY 4.0, EightProbeVideos.zip, 36.4 GB) only to check the RAW size.
python -c "
import json, urllib.request
for f in json.load(urllib.request.urlopen('https://api.figshare.com/v2/articles/7739750'))['files']:
    print(f['download_url'], f['name'])" | while read url name; do curl -sL -o "$name" "$url"; done
unzip -q spks.zip && unzip -q faces.zip
cd ../src && cp /path/to/ladys/data/stringer2019/stringer_extract.py . && python stringer_extract.py
```

On HAL this lives in `~/ismael/stringer2019/` (`data/`, `src/`, `tables/`). `stringer_extract.py`
records every file of both figshare items and its size in `release_files.csv`.

- `stringer_extract.py`: writes `sessions`, `probes`, `units`, `sites` parquet tables,
  `raster.npz` (30 s of the median-units mouse with three face-motion components) and
  `release_files.csv`. Downloads the Allen CCF structure graph (`ccf_ontology.json`) on first run.
  Pairs `spks(k)` with `probeLocations(mouse).probe(k)` as in the released `ephysLoad.m`; the
  authors' `alignFaces30Hz.m` reorders probes `[1 2 7 8 3 4 5 6]`, and the data cannot tell
  which is right.

The tables look like:

```
data/stringer2019/tables/sessions.parquet
data/stringer2019/tables/probes.parquet
data/stringer2019/tables/units.parquet
data/stringer2019/tables/sites.parquet
data/stringer2019/tables/raster.npz
data/stringer2019/tables/release_files.csv
```

The probe figure (`tutorials/figures/stringer_probes.png`) is rendered with brainrender from
`sites.parquet`, outside the notebook.
