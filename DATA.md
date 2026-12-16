# Download Allen VCN and IBL BrainWideBench

From a checkout with `pip install -e .`, start with one 17.5 MB recording.

```bash
export NLB2_DATA_CACHE="$HOME/neurodata"
nlb2 data plan ibl_bwb tiny
nlb2 data fetch ibl_bwb tiny --max-bytes 20000000
nlb2 data verify ibl_bwb tiny
```

`plan` works offline. It prints ordered session IDs, partitions, S3 URIs, ETags, total bytes, cache directory and hashes of the YAML, catalog and session manifest. Save the JSON to record the selection. All commands require an explicit subset. The size cap includes cache hits. For download-only use, install PyYAML, pydantic 2 and filelock 3.13+ and run `PYTHONPATH=src python -m nlb2_data` with the same arguments.

| Config | tiny | small | full |
|---|---|---|---|
| [Allen VCN](src/nlb2_data/datasets/allen_vcn.yaml) | 1 training session, 3.04 GB | 8 train, 1 val, 1 test, 26.27 GB | 58 NWBs, 144.97 GB |
| [IBL BWB](src/nlb2_data/datasets/ibl_bwb.yaml) | 1 pretraining session, 17.5 MB | 10 pretrain, 2 eval, 4.18 GB | 452 H5s, 141.86 GB |

The products are [Allen Visual Coding Neuropixels](https://registry.opendata.aws/allen-brain-observatory/) session NWBs without separate LFP files and [BrainWideBench](https://registry.opendata.aws/ibl-brain-wide-bench/) 2026 `selected_units` recordings for neural prediction. BWB also offers `all_units` and the original IBL data separately. See the [BWB guide](https://brainbench-org.github.io/ibl-bwb/guides/dataset.html) for the AWS CLI equivalents. Respect the source datasets' terms and citation guidelines.

## Select sessions

Use `--config my.yaml` with any command to supply a complete replacement YAML. For example, save this file and run `nlb2 data plan allen_vcn pair --config my.yaml`.

```yaml
name: allen_vcn
download:
  product: session_nwb
  directory: Allen_VCN
subsets:
  pair: {ids: ["757216464", "771160300"]}
  by_count: {train: 2, val: 1, test: 1}
  connectivity: {group: fc}
  full: all
```

Each selection uses one of quoted IDs, partition counts, a source group or `all`. Source groups are `bo` and `fc` for Allen, `pretrain` and `eval` for BWB. Counts take a prefix of each partition in [sessions.csv](src/nlb2_data/sessions.csv). Omitted partitions contribute zero. The planner checks that tiny ⊆ small ⊆ full whenever those names occur. Download paths depend only on the cache root, dataset directory and source key, so overlapping subsets share files.

## Cache and recovery

- `--cache` overrides `NLB2_DATA_CACHE`, which defaults to `~/.cache/nlb2`. Files live at `<root>/Allen_VCN/<S3 key>` or `<root>/IBL_BWB/<S3 key>`. Choose a trusted local directory. No AWS credentials are needed.
- Rerun the same fetch after interruption. Each recording has a writer lock and a version-specific partial file. Range requests check the pinned ETag, offsets and length. Transient network errors and short responses retry with backoff (`--retries 3` by default).
- Each fetch checks the size and reproduces the multipart MD5 ETag from the [catalog](src/nlb2_data/catalog.csv) before promoting a file atomically. A corrupt resumed file gets one clean retry. The pinned objects use 8 MiB parts. This is specific to these releases, since an S3 ETag is not generally a whole-file MD5. An unexpected layout fails verification.
- A sibling `.checksums.json` stores the full-file MD5 and SHA-256 computed locally. Reuse checks the bytes against the catalog and any existing receipt. A valid file without a receipt gets one on fetch. These checks detect accidental corruption and assume a trusted catalog.
- `verify` reads every selected file offline and reports missing or corrupt entries without writing. For example, `nlb2 data fetch ibl_bwb tiny --repair` replaces corrupt recordings only after a replacement passes verification. Allow space for both copies.

## Split provenance

The download MVP selects complete sessions. It does not assign trials or neurons or change the training loaders. Allen's **provisional** 46/6/6 split groups by specimen. BWB preserves its 423/29 published assignment with no subject overlap. The inventory uses Allen specimen IDs and IBL session subject names. To reproduce ranks and partitions from the dataset, ID and subject columns, run the following from the repository root.

```bash
PYTHONPATH=src python -m nlb2_data.build_manifest /tmp/sessions.csv --seed 42 --allen-fractions 0.8 0.1 0.1
diff src/nlb2_data/sessions.csv /tmp/sessions.csv
```

The generator orders subjects and sessions deterministically using SHA-256, keeping each original pilot session first in its partition. Fetch reads the committed assignments. Regeneration is a separate review step when changing the roster or proportions.

[BWB's source](https://github.com/brainbench-org/ibl-bwb/blob/a60f41fbeb192dc17690fa475884bb4b40790d86/ibl_brain_wide_bench_2026/pipeline.py#L1525-L1625) records neural prediction intervals under `ts2_{train,val,test}_domain` in evaluation files. It repeats train → test → train → validation → test over five-minute blocks, adjusts edges around trials and skips to a trial start after a minimum 20-second gap. The 40/20/40 fractions describe the schedule. Exact trial counts can vary. The chronological TS1 domains are separate. Read the published intervals directly when preparing BWB tasks.

## Python

```python
from nlb2_data import plan
from nlb2_data.transfer import fetch, verify

selection = plan("ibl_bwb", "tiny")
print(selection["bytes"])
path, transferred = fetch("ibl_bwb", "tiny", max_bytes=20_000_000)[0]
print(path, transferred, verify("ibl_bwb", "tiny")[path]["md5"])
```

## Read an existing recording

Pass a path returned by fetch or your own local file. The reader uses h5py and
NumPy, opens the source read-only, and never downloads or copies a recording.

```python
from nlb2_data.recording import open_recording

with open_recording(path) as rec:
    print(rec.dataset, rec.id, len(rec.unit_ids), rec.event_types, rec.domains)
    kind = "trials" if rec.dataset == "ibl_bwb" else "flashes_presentations"
    ids, starts, stops = rec.events(kind)
    window = rec.spikes(starts[0], starts[0] + 0.2)
    counts = window.counts(10)  # 10 x units, 20 ms bins
    for name in rec.domains:
        lo, hi = rec.intervals(name)
        print(name, len(lo))
```

Windows use absolute recording seconds and exclude the right endpoint.
Unit indices address window.unit_ids, including silent units. Event IDs and
intervals follow the source data. This reader performs no trial filtering or
behavior alignment. The IBL pretraining example exposes pretrain_train_domain
and pretrain_val_domain. Allen stimulus presentations have no assigned split.

Allen defaults to every source unit. To reproduce the pilot filter, use
`open_recording(path, qc="allen_default")` (good quality, ISI violations < 0.5,
amplitude cutoff < 0.1, presence ratio > 0.9). NWB spikes are stored per unit,
so repeating disk searches for each trial is expensive. For nearby windows,
read the block once and call `block.slice(start, stop)` in memory. Keep blocks
bounded to fit RAM. With torch_brain installed, `window.to_torch_brain()`
creates a spike-only Data object, preserving the original time axis.
