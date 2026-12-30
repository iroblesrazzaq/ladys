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

## Load one session

```python
from nlb2.bench import BenchmarkDataModule
from nlb2.models import LFADSConfig

data = BenchmarkDataModule("ibl-cosmooth-v1-draft", "f4eb56a4-8bf8-4bbc-a8f3-6e6535134bad", seed=42)
data.setup()
visible, hidden = data.unit_ids
model = LFADSConfig(dt=data.config.windows.dt, readout_neurons=len(visible) + len(hidden)).build(
    data.n_neurons, data.n_time
)
transform = model.input_transform()
train = data.train_loader(transform=transform)
valid = data.valid_loader(transform=transform)
test = data.test_loader(transform=transform)
```

Reuse the training loader across epochs for fresh seeded offsets. Published NLB windows
only shuffle. Validation and test keep fixed order. Apply `score_mask` when scoring
overlapping tails. For decoding use `data.target_loader(name, split, transform=transform)`
for each readout. It returns the aligned `target` and validity mask separately.

The default `spikes` tensor contains visible counts. Co-smoothing keeps `heldout_spikes`
separate for the loss and metrics. A model can return a callable from `input_transform()`
to receive visible spike events in window-relative seconds with unit IDs and session ID.
Pass its result to all loaders. The batch keeps the global `start` in seconds.

IBL and Allen read spikes lazily by default. Use `in_memory=True` to preload one
session. NLB uses its existing in-memory connector. Run `nlb2 bench check` separately
for full verification. To compare loader speeds on cached data, run
`python tools/benchmark_loader.py STANDARD SESSION`.

## Change a standard

Copy the YAML file, edit it, and give its path to `nlb2 bench check`. A changed standard is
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
| Splits, windows, held-out units | Lock file next to the standard, verified by `nlb2 bench check` |
