# Recording selection

Start with [Allen VCN](allen_vcn.yaml) or [IBL BrainWideBench](ibl_bwb.yaml). Run `nlb2 data download -c my.yaml --dry-run` to save or inspect the JSON plan offline. Omit `--dry-run` to fetch the files.

```yaml
download:
  dataset: allen_vcn
  sessions: {train: 2, val: 1, test: 1}
  max_bytes: 15000000000
```

| Dataset | tiny | small | full |
|---|---|---|---|
| Allen VCN, session NWBs | 1 train | 8 train, 1 val, 1 test | 58 sessions, 145 GB |
| IBL BWB, 2026 selected units | 1 pretrain | 10 pretrain, 2 eval | 452 sessions, 142 GB |

`sessions` accepts a preset, partition counts, or quoted IDs such as `["757216464", "771160300"]`. Both `full` and `all` select the frozen catalog. The optional byte cap includes cache hits. Adjust the example cap when enlarging a selection.

## Whole-session splits

The [defaults](../../src/nlb2/data/default_splits.yaml) apply to the entire catalog before selection. Counts take a prefix of each ranked partition. Allen groups by mouse and stratifies by protocol, with three BO and three FC sessions each in validation and test. BWB preserves its 423 pretraining and 29 evaluation sessions.

An optional top-level `split` replaces the default recipe. For example, to hold out later sessions within each BWB mouse for a custom experiment, use

```yaml
download:
  dataset: ibl_bwb
  sessions: small
split:
  strategy: chronological
  fractions: [0.6, 0.2, 0.2]
```

Chronological splits round the two boundaries per mouse and keep at least the first session in training. Some mice contribute no validation or test sessions. Allen has one session per mouse. For a new mouse-disjoint split, use `strategy: subject_disjoint` with a seed and optional Allen `stratify_by: [session_type]`. Custom train/val/test splits use the same subset counts as Allen. Subsets share the recording cache.

## Python

```python
from nlb2.data import catalog, download, session_splits

table = catalog("allen_vcn")
groups = session_splits(table)
files = table.files(groups["train"][:1])
paths = download(files)
```

To review an inventory refresh, run `python tools/build_catalogs.py /tmp/candidates` and compare the output to [the packaged CSVs](../../src/nlb2/data/catalogs). This reads only public metadata. Changing a roster can change split membership. Save the dry-run JSON with results to record the catalog digest and exact session IDs.
