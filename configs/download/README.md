# Recording selection

Preview a recipe with `nlb2 data download -c my.yaml --dry-run`. Omit `--dry-run` to download and verify the selected files.

```yaml
download:
  dataset: allen_vcn
  sessions: small
  seed: 42  # optional
```

| Dataset | tiny | small | full |
|---|---|---|---|
| [Allen VCN](allen_vcn.yaml) | 1 session, 2.86 GB | 10 sessions, 26.76 GB | 58 sessions, 145 GB |
| [IBL BrainWideBench](ibl_bwb.yaml) | 1 session, 236 MB | 10 sessions, 3.09 GB | 452 sessions, 142 GB |

Every dataset shares the [default seed and counts](../../src/nlb2/data/default_subsets.yaml). A dataset with fewer than 10 sessions returns all of them for `small`; an explicit count such as `sessions: 12` fails if the catalog is smaller. The seed orders subjects and each subject's sessions. Selection takes one session per subject per round until it reaches the requested count. With the same seed and catalog, `tiny` is a prefix of `small` and both are prefixes of `full`, regardless of local cache contents.

Use a positive count such as `sessions: 5` or specify exact IDs in order, e.g. `sessions: ["757216464", "771160300"]`. Both `full` and `all` select the frozen catalog. BWB's published `pretrain` and `eval` labels remain available as `source_group` metadata. Subset selection assigns no train, validation or test roles.

```python
from nlb2.data import catalog, download

table = catalog("allen_vcn")
ids = table.ordered_ids(seed=42)[:5]
paths = download(table.files(ids))
```

To review an inventory refresh, run `python tools/build_catalogs.py /tmp/candidates` and compare the output to [the packaged CSVs](../../src/nlb2/data/catalogs). This reads only public metadata. Save the dry-run JSON to record the catalog digest, seed and selected IDs.
