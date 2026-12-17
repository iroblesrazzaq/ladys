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

The download MVP selects whole sessions. Trial and neuron splits and the training loaders are unchanged. BWB keeps its published 423/29 assignment with disjoint subjects.

[Allen v2](src/nlb2_data/splits/allen_vcn_v2.yaml) groups by specimen and stratifies by recording protocol. Each of the 58 sessions has a distinct specimen.

| Protocol | Train | Validation | Test |
|---|---:|---:|---:|
| Brain Observatory | 26 | 3 | 3 |
| Functional Connectivity | 20 | 3 | 3 |

Within each protocol the generator orders specimens by seeded SHA-256, rounds the validation and test counts separately and assigns the remainder to training. Seed 42 preserves the original training set. A second seed orders only the held-out mice within each protocol. Session ranks use the first seed and keep the original pilot examples first.

Compared with [v1](src/nlb2_data/splits/allen_vcn_v1.yaml), two BO sessions moved from validation to test and two FC sessions moved the other way. All training sessions and both `tiny` and `small` stayed fixed. Report the manifest hash with results. Earlier validation sessions now appear in test, so avoid evaluating models tuned on v1 validation against v2 test.

For the default roster, we chose the first nonnegative holdout seed (16) that kept the small subset, made only four moves and kept each mouse line's validation and test counts within one of each other. Sex and genotype have no quotas. The 12 held-out mice include one female, in test. No neural measurements or model scores informed selection.

Regenerate the frozen manifest offline from the catalog and the dataset, ID and subject columns of `sessions.csv`.

```bash
PYTHONPATH=src python -m nlb2_data.build_manifest /tmp/sessions.csv
diff src/nlb2_data/sessions.csv /tmp/sessions.csv
```

Use `--allen-split src/nlb2_data/splits/allen_vcn_v1.yaml` to reproduce the previous manifest or supply your own recipe. Set `stratify_by: []` to pool protocols. The fractions are in train, validation, test order. Each stratum needs enough subjects for all three partitions. Review generated assignments before replacing `sessions.csv`. Download commands read that frozen file and never resplit data.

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

## Live S3 tests

Both checks are skipped by default. Run these commands separately from the repo root with pytest and h5py installed. Each creates a fresh temporary cache and cleans it up on exit. Set TMPDIR to a volume with sufficient free space. Neither test uses your regular download cache.

```bash
NLB2_LIVE_BWB=1 PYTHONPATH=src python -m pytest -q -s tests/test_live_s3.py -k bwb
NLB2_LIVE_ALLEN=1 PYTHONPATH=src python -m pytest -q -s tests/test_live_s3.py -k allen
```

- **BWB** downloads about 35 MB. It seeds a 1 MiB partial recording, checks the actual HTTP resume offset, corrupts one byte and verifies a repaired copy against the original hashes.
- **Allen** downloads the complete 3.04 GB tiny NWB. It checks the session ID, unit and flash counts, independent MD5, offline verification and zero-byte cache reuse.

The downloader returns local paths. Spike-window reading and conversion remain experimental on the data compatibility branch.
