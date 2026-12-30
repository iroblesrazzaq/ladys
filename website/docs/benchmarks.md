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

## Test animals for pretrained models

A pretrained model must not see the test animals during pretraining. The catalog field
`source_group` marks each session as `pretrain` or `eval`:

| Dataset | `pretrain` | `eval` | Rule |
| --- | --- | --- | --- |
| `ibl_bwb` | 423 | 29 | The published BrainWideBench groups |
| `allen_vcn` | 46 | 12 | The first six mice of each protocol, ranked by a hash of the mouse ID |

The Allen rule uses no scores or data. The Allen standards keep all 58 sessions, because models
that train on one session need no pretraining set. Report pretrained models on the 12 `eval`
sessions, and compare other models with them on the same 12. To check only these sessions, copy
the standard and set `sessions: eval`.

## Run a model on one session

```bash
nlb2 run -c configs/experiment/real/ibl_bwb/lfads/smoke.yaml
```

Choose one recipe under `configs/experiment/real/`. To switch sessions, edit
`dataset.session` in a copy of the recipe. Keep Allen IDs quoted.

| Recipe | Default session | Split |
| --- | --- | --- |
| `ibl_bwb/lfads/smoke.yaml` | `f4eb56a4-8bf8-4bbc-a8f3-6e6535134bad` | Interleaved, 20 ms bins |
| `allen_vcn/lfads/smoke.yaml` | `757216464` | Within each stimulus block, 20 ms bins |
| `nlb/lfads/maze.yaml` | `mc_maze_small` | Published 700 ms windows, 5 ms bins |
| `nlb/lfads/reach.yaml` | `mc_rtt` | Published 600 ms windows, 5 ms bins |

The Maze recipe also accepts `mc_maze`, `mc_maze_medium` and `mc_maze_large`.
The reach recipe also accepts `area2_bump`. NLB1 supplies held-out test counts
in fixed bins and no spike times. NLB2 keeps them as counts, so these runs preserve
its split, windows and neuron mask. They fit on train alone. The leaderboard combines
train and validation for the final fit, so compare scores only within this protocol.

These recipes use LFADS. The three-epoch CPU check downloads and converts one missing session, trains
the model, selects the best validation checkpoint and scores it once on test.
For a training run, increase `trainer.epochs`. Leave `dataset.score_test`
off while tuning. Runs with a callback always skip test evaluation.

- The model input has the same held-in units throughout. Only held-out units contribute
  to co-smoothing.
- `co_bps` is validation bits per spike. `test_co_bps` is the final test score.
  Both count each eligible bin once. Prediction files store expected counts per
  bin, observed spikes and the scoring mask.
- `dataset.seed` sets window sampling, `experiment.training_seed` sets training
  randomness and `experiment.evaluation_seed` controls evaluation sampling.

### Choose a model

To use another model, replace the `model` section, for example with `name: gpfa`.

| Models | How they learn the held-out units |
| --- | --- |
| `lfads`, `ndt`, `stndt`, `langevin_flow` | They read the held-in units and are trained to predict all units |
| `gpfa`, `bgpfa`, `kalman`, `cassm`, `smoothing` | They are fitted on the held-in units. A readout fitted on the training split then predicts the held-out units |

`ilqr_vae`, `mint` and `psth` stop with an error. The iLQR-VAE encoder reads the held-out
units during training. MINT and PSTH need trials that are aligned to a condition.

- The standard sets the number of units and the bin width. Leave these fields out of the
  recipe. A value that disagrees with the standard stops the run.
- If the session has an odd number of units, set `embed_dim: 2` for NDT or `num_heads: 1` for STNDT.
  Their attention heads must divide the model width.
- `bgpfa` fits all training windows at once, so its memory grows with the session. It draws random
  samples, so compare runs over several training seeds. The older `mc_maze_small` data module uses
  the random state differently, so the same seed gives another score there. The score also depends on
  `trainer.batch_size`: a batch with all training windows reuses the fitted latents for the readout,
  and smaller batches infer them again.
- `gpfa`, `kalman` and `cassm` accept `preprocessing.observations`. Each window is processed
  alone and only at the input. The targets and the scores always use raw counts.
- Bins that occur in two overlapping windows count once in the fitted readouts and the scores.
  The validation loss of `lfads`, `ndt`, `stndt`, `langevin_flow` and `smoothing` also counts them
  once. For `gpfa`, `bgpfa`, `kalman` and `cassm` the validation loss is a likelihood or bound for
  whole windows, so it includes repeated bins. It does not select the checkpoint.

Set `dataset.standard` to a shipped name, a YAML path or the full standard
mapping. The run directory includes the resolved standard in `config.json`.
Before training, `nlb2 run` compares the units, spikes, held-out mask, splits,
windows and binned counts with the lock file. It stops if a shipped standard differs. A changed standard
runs as `custom`. `provenance.json` saves the lock result, these hashes, the code
version, the package versions and the CPU thread count. Another thread count can give
slightly different scores.
Use `nlb2 run -c <run-directory>/config.json` to retrain from scratch.
Resuming a partially trained session is unsupported.

## Decode velocity in NLB 2021

| Standard | Sessions | Target | Lag |
| --- | --- | --- | --- |
| `nlb-maze-decoding` | `mc_maze` | Hand velocity | 100 ms |
| `nlb-maze-scaling-decoding` | `mc_maze_large`, `mc_maze_medium`, `mc_maze_small` | Hand velocity | 120 ms |
| `nlb-rtt-decoding` | `mc_rtt` | Finger velocity | 140 ms |
| `nlb-area2-decoding` | `area2_bump` | Hand velocity | -20 ms |

The split, windows, 5 ms bins and lags are those of NLB 2021. The test values are its published
evaluation data. The training values agree with its published values.
Two points differ from the NLB 2021 leaderboard:

- The input has only the held-in units. The held-out units have no spike times in the test
  trials. NLB 2021 decodes from the predicted rates of all units.
- NLB 2021 fits separate decoders for active and passive trials in Area2_Bump. The standard does
  not choose a decoder. The passive trials are marked in `windows.passive`.

## Decode movement in FALCON

| Standard | Sessions | Targets | Split gap |
| --- | --- | --- | --- |
| `falcon-m1-decoding` | 8 held-in, 52 to 61 minutes | Activity of 16 muscles | 20 s |
| `falcon-m2-decoding` | 7 held-in, 4 to 7 minutes | Velocity of 2 finger groups | 5 s |

Each session is fitted, validated and tested alone, in time order (40% / 20% / 40% of the trials).
The windows are 1 s long, have 20 ms bins, and use only the time that FALCON scores (`eval_mask`).

- FALCON itself tests decoders on later days. These standards do not, so their scores are not
  FALCON leaderboard scores. The held-out files (44 to 179 s) are too short to split.
- The minival files are copies of the start of the calibration files. NLB2 ignores them.
- The inputs are threshold crossings on channels, not sorted neurons. There is no unit filter.
  Channels without spikes are removed.
- Each value is paired with the 20 ms bin that the FALCON decoders use: the bin before the
  timestamp in M1, and the bin after it in M2.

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
| `lag_s` | Read the signal this long after each spike bin. A negative value reads it before the bin |
| `events: true` | The signal holds events per second. Return the number of events per bin |
| `required: false` | Skip a session that does not have the signal |

Unit filters compare one field with one value, for example `firing_rate > 1`. Boolean fields need
`== True` or `== False`.

Split rules:

| Rule | Behavior |
| --- | --- |
| `chronological` | One train, validation and test period. Fractions count task time, not clock time. |
| `interleaved` | Allocate whole, trial-aligned chunks across the session by usable chunk count. |
| `blockwise` | A chronological split inside every block, such as a stimulus block. |
| `published` | The split that the authors gave to each trial (NLB 2021). It has no gap. |

To try 70/20/10, copy `src/nlb2/bench/standards/ibl-cosmooth-v1-draft.yaml` to
`custom.yaml`, replace its `split` section with the following and run
`nlb2 bench check custom.yaml`.

```yaml
split:
  rule: interleaved
  by: task
  fractions: {train: 0.7, val: 0.2, test: 0.1}
  chunk_s: 300
  gap_s: 20
```

All three fractions must be positive and sum to one. Only `interleaved` uses
`chunk_s`. It leaves a gap between chunks and skips any without a complete
eligible window. With 13 usable chunks, 70/20/10 gives 9 train, 3 validation
and 1 test. Each split gets at least one chunk. If fewer than three qualify,
try shorter chunks.

NLB2 rounds by largest remainder, then assigns each successive chunk to the
split furthest behind its quota so far. Ties favor train, then validation, then
test. YAML key order has no effect. This replaces the earlier draft's fixed
`pattern` and changes IBL co-smoothing assignments even at 40/20/40.

For co-smoothing, `heldout_fraction` sets the share of units hidden in both
validation and test. Keep `heldout_seed: null` for the reference ranking or
set an integer to change only the mask. Published masks use `heldout_field`.

## Add a dataset

1. Add its files to the catalog in `nlb2/data/catalogs`.
2. Write a connector in `nlb2/bench/connectors`. It needs `VERSION` and
   `load(paths, keep)`, and returns a `torch_brain` `Data` object.
3. Write a YAML standard that names its intervals and signals.

`nlb2.bench.contract` lists the required fields. NLB2 checks them each time it loads a
recording, and one error lists every broken rule. If a source gives only counts for some units, put them
in `binned`. Do not invent spike times.

## What has a version

| Part | How it is fixed |
| --- | --- |
| Source files | Checksums in the catalog |
| Connector | `VERSION`; increase it when the output changes |
| Standard | Name and hash. Never edit a released standard: make a new name |
| Splits, windows, held-out units, binned counts | Lock file next to the standard, verified by `nlb2 bench check` |
