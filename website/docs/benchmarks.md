# Benchmark Standards

A **standard** is a YAML file that fixes one benchmark: the sessions, units, splits,
windows, held-out neurons and targets. All shipped standards are drafts (`v1-draft`)
and can still change.

```bash
nlb2 bench list
nlb2 bench check ibl-cosmooth-v1-draft --jobs 8
```

`check` downloads each recording if it is not in the cache. It then compares the splits
with the lock file.

```python
from nlb2.bench import load_standard, prepare

standard = load_standard("ibl-cosmooth-v1-draft")
session = prepare(standard, standard.session_ids()[0])
starts, scored = session.windows["train"]
counts = session.counts(starts)  # (window, bin, unit)
```

## Run a baseline

The scores and decoders are in `nlb2.bench.scoring`. They read the standards, but the
standards do not depend on them. The scoring rules are not final.

```bash
nlb2 bench run ibl-cosmooth-v1-draft --baseline smoothing -o runs/ibl_smoothing --device cuda
```

`run` downloads each recording if it is not in the cache. It writes:

- `run.json`: the standard with all its settings and hash, the baseline, and the code version.
- One JSON file for each session. These files are the main result.
- `summary.json`: the mean, median and range over sessions.

Start the same command again to continue an interrupted run.

| Task | Readout | Score |
| --- | --- | --- |
| Co-smoothing | None for a model that gives its own rates; else Poisson regression to the held-out units | Bits per spike |
| Decoding, signal | Ridge regression | R² |
| Decoding, event counts | Poisson regression | Poisson D² |
| Decoding, label | Ridge on one-hot labels with equal class weight | Balanced accuracy |

The readout fits on the train split. The validation split chooses the settings. The test
split only gives the score.

## Score your own model

```python
from nlb2.bench.scoring.evaluate import evaluate

scores = evaluate(session, {"my model": encode})
```

`nlb2.bench.scoring.evaluate` describes what `encode` gets and returns. A model trains on all
units of the train split. In co-smoothing it then gets only the held-in units. Train your
model only on time in `session.splits["train"]`.

## Change a standard

Copy the YAML file, edit it, and give its path to `nlb2 bench check` or `run`. A changed standard is
reported as `custom (name)`, so its scores cannot pass as official scores.

A target says what to decode and when. It does not say how to score it:

| Setting | Meaning |
| --- | --- |
| `signal` or `label` | A continuous signal, or one value per trial such as `trials.choice` |
| `align`, `offset_s` | Start a window at this event, plus an offset. Without `align`, the standard windows are used |
| `events: true` | The signal holds events per second. Return the number of events per bin |
| `required: false` | Skip a session that does not have the signal |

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
