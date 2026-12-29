# Benchmark Standards

A **standard** is a YAML file that fixes one benchmark: the sessions, units, splits,
windows, held-out neurons and targets. All shipped standards are drafts (`v1-draft`)
and can still change.

## Run a baseline

```bash
nlb2 bench list
nlb2 bench check ibl-cosmooth-v1-draft --jobs 8
nlb2 bench run ibl-cosmooth-v1-draft --baseline smoothing -o runs/ibl_smoothing --device cuda
```

`run` downloads each recording if it is not in the cache. It writes:

- `run.json`: the standard with all its settings and hash, the baseline, and the code version.
- One JSON file for each session. These files are the main result.
- `summary.json`: the mean, median and range over sessions.

Start the same command again to continue an interrupted run.

| Task | Representation gets | Readout |
| --- | --- | --- |
| Co-smoothing | Spike counts of the held-in units | Poisson regression to the held-out units |
| Decoding | Spike counts of all kept units | Ridge regression (signals), Poisson regression (event counts), or ridge on one-hot labels with equal class weight (labels) |

The representation stays frozen. The readout fits on the train split. The validation split
chooses the settings. The test split only gives the score.

## Use a standard with your own model

```python
from nlb2.bench import load_standard, prepare
from nlb2.bench.evaluate import evaluate

standard = load_standard("ibl-cosmooth-v1-draft")
session = prepare(standard, standard.session_ids()[0])

starts, scored = session.windows["train"]
counts = session.counts(starts)[..., ~session.heldout]  # (window, bin, unit)

# encode(counts, starts) returns (window, bin, feature). It never sees held-out units.
scores = evaluate(session, {"my model": encode})
```

Train your model only on time in `session.splits["train"]`.

## Change a standard

Copy the YAML file, edit it, and give its path to `nlb2 bench run`. A changed standard is
reported as `custom (name)`, so its scores cannot pass as official scores.

Split rules:

| Rule | Behavior |
| --- | --- |
| `chronological` | One train, validation and test period. Fractions count task time, not clock time. |
| `interleaved` | Fixed-length chunks that repeat a pattern. |
| `blockwise` | A chronological split inside every block, such as a stimulus block. |
| `published` | The split that the authors gave to each trial (NLB 2021). It has no gap. |

The other rules keep `gap_s` seconds between data of different splits.

For co-smoothing, set `heldout_fraction` for a hashed mask, or `heldout_field` for a
published mask.

## Add a dataset

1. Add its files to the catalog in `nlb2/data/catalogs`.
2. Write a connector in `nlb2/bench/connectors`. It needs `VERSION` and
   `load(paths, keep)`, and returns a `torch_brain` `Data` object.
3. Write a YAML standard that names its intervals and signals.

`nlb2.bench.contract` lists the required fields. NLB2 checks them each time it loads a
recording, and one error lists every broken rule.

## What has a version

| Part | How it is fixed |
| --- | --- |
| Source files | Checksums in the catalog |
| Connector | `VERSION`; increase it when the output changes |
| Standard | Name and hash. Never edit a released standard: make a new name |
| Splits, windows, held-out units | Lock file next to the standard, compared on every run |
