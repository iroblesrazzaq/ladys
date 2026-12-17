# Recording selection

`nlb2 data download` reads [datasets.yaml](../../src/nlb2/data/datasets.yaml), which takes one session from every dataset. Add `--dry-run` to print the sessions, subjects and bytes without downloading.

```yaml
seed: 42

presets:
  tiny: &tiny 1
  small: &small 10
  full: &full all

datasets:
  allen_vcn: *tiny
  ibl_bwb: *tiny
```

To customize, copy the file, edit `datasets`, and pass it with `-c my.yaml`. Each value is a preset alias, a count such as `5`, `all`, or session IDs in order, e.g. `["757216464", "771160300"]`. Delete a line to skip that dataset. Anchors only work within one file, so a custom file defines its own presets or uses plain counts.

| Dataset | tiny | small | full |
|---|---|---|---|
| Allen VCN | 1 session, 2.86 GB | 10 sessions, 26.76 GB | 58 sessions, 145 GB |
| IBL BrainWideBench | 1 session, 236 MB | 10 sessions, 3.09 GB | 452 sessions, 142 GB |

The seed orders subjects and each subject's sessions, and selection takes one session per subject per round. With the same seed and catalog, `tiny` is a prefix of `small` and both are prefixes of `full`, regardless of local cache contents. A count larger than a catalog returns the whole catalog and adds a `note` to the report. BWB's published `pretrain` and `eval` labels remain available as `source_group` metadata. Selection assigns no train, validation or test roles.

```python
from nlb2.data import catalog, download

table = catalog("allen_vcn")
ids = table.ordered_ids(seed=42)[:5]
paths = download(table.files(ids))
```

To review an inventory refresh, run `python tools/build_catalogs.py /tmp/candidates` and compare the output to [the packaged CSVs](../../src/nlb2/data/catalogs). This reads only public metadata. Save the dry-run JSON to record the catalog digests, seed and selected IDs.
