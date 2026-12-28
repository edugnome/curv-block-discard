# Reproducing the results

Start with the included measurements to [recalculate the tables](#tables) and
[render the figures](#figures). To evaluate a new update, you need just
[one checkpoint](#work-with-one-checkpoint). To regenerate the checkpoint
itself, start with the [original training inputs](#recreate-the-tensors-from-the-training-inputs).

## Installation and first check

Choose either uv or pip and run the commands from the repository root.
The examples assume Linux, Python 3.12 and GNU Make. We tested the offline
calculations with CPython 3.12.14 and 3.12.16.

### Install with uv

The project declares its dependencies in [pyproject.toml](pyproject.toml).
[uv.lock](uv.lock) records the exact versions and file hashes for installation.
We used uv 0.13.7.
Start in a fresh checkout: `uv sync` makes `.venv` match the selected packages
and removes packages outside that selection. Choose one command:

| Task                                      | Command                                           |
| ----------------------------------------- | ------------------------------------------------- |
| Tables, figure data and numerical exports | `uv sync --locked`                                |
| Network measurements and tensor analysis  | `uv sync --locked --extra measure`                |
| Measurement code and tests                | `uv sync --locked --extra measure --extra dev`    |
| Full reference setup on Linux x86-64      | `uv sync --locked --all-extras --group reference` |

The base environment uses NumPy 2.4.4 and SciPy 1.17.1. The full environment
includes PyTorch 2.11.0, CUDA 13.0 libraries, the packages for pretrained decoders
and the development tools. To check the base installation, run:

```sh
. .venv/bin/activate
uv lock --check
uv sync --locked --check
uv pip check
```

For a larger environment, repeat the same selection when checking it. For
example, use `uv sync --locked --all-extras --group reference --check` for
the full installation. The three checks confirm that the lock matches the
project, the environment matches the selection and the dependencies agree.

### Install with pip

For the base environment:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

Pip reads `pyproject.toml` directly. For other tasks, replace the last command
with one of the following:

| Task                                                      | Installation from the source directory   |
| --------------------------------------------------------- | ---------------------------------------- |
| Evaluate network updates, process tensors or train models | `python -m pip install '.[measure]'`     |
| Include pretrained decoders                               | `python -m pip install '.[measure,llm]'` |
| Run the test suite, Ruff and mypy                         | `python -m pip install '.[measure,dev]'` |

For the full reference environment on Linux x86-64, use pip 25.1 or later:

```sh
python -m pip install --group reference '.[measure,llm,dev]'
```

The `reference` group pins the transitive dependencies for this platform.
Run `python -m pip check` to check the installed dependencies.

### Check the measurements

With either installation, activate `.venv` and run:

```sh
make verify-data
make smoke
```

`make verify-data` compares 80 files with the [reference inventory](data/SHA256SUMS)
and checks the pairings, 5,805 losses and 660 acceptance decisions. `make smoke`
prints the losses for ResNet-18 on CUB-200-2011, run 105, step 20. The full
correction gives 1.96681 on the construction batch. Both commands run on a CPU.
For the development or full environment, `make check PYTHON=python` also runs
Ruff, mypy and the CPU tests.

## Tables

Each calculation writes to a new directory. From a different working
directory, use `off-block-hessian reproduce OUTPUT --root SOURCE --tables-only`,
where `SOURCE` contains `data/` and `figures/`. The [data guide](data/README.md)
locates the observation tables, reduced systems and original trial records.
The Python wheel contains the library; use the source distribution for the records.

| Command                                         | Output                                                        |
| ----------------------------------------------- | ------------------------------------------------------------- |
| `make tables OUT=runs/tables`                   | Table rows, numerical summaries and figure coordinates        |
| `make reproduce OUT=runs/article`               | The same files plus five vector PDFs                          |
| `make export-data OUT=runs/records`             | Individual observations, decisions and derived contrasts      |
| `off-block-hessian export --paired runs/paired` | Paired sensitivity results and an independent numerical check |

`tables.txt` lists the rows in reading order. [The index](data/study/tables.csv)
gives their TeX filenames in `tables/main/` and `tables/s1/`. In the main
article Table 1 describes the comparisons. Table B.1 counts the sampling
units. Table H.6 evaluates a two-dimensional quadratic example. The other
46 tables summarise experimental records. `summary.json` includes the
estimates used in the text and the preliminary damping decision.
`verification.json` reports the counts of input files, observations and decisions.

### Check one result

```sh
off-block-hessian inspect resnet18-cub 105 20
off-block-hessian inspect resnet18-cub 105 20 --draw S
```

In the first output, subtract `A.rest` from `A.full` to obtain the original
contrast in Table E.4. Subtract `A.rest_F` instead to compare at the length
of the full correction. For the other length subtract `A.rest` from
`A.full_B`. These differences round to −0.02451, +0.04416 and +0.03707.
The full correction wins the first comparison and loses both matched ones.
The table uses the unrounded observations throughout.

To calculate the first contrast on the four other training minibatches:

```python
from pathlib import Path
from statistics import mean

from off_block_hessian.records.article import paired_states

state = paired_states(Path.cwd(), "P")["resnet18-cub", 105, 20]
batches = [readings[0] for readings in state["b"]["reads"].values()]
print(mean(b["full"] - b["rest"] for b in batches))
```

This gives +0.02775 to five decimal places. Changing the batch changes both
the images and the statistics used by batch normalisation. The four batches
are repeated evaluations of one checkpoint.

### How the calculations are grouped

| Study                                              | Where to start                                                                                                                                                                                      |
| -------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Pilot, activation decisions and basis accuracy (D) | [Pilot analysis](src/off_block_hessian/analysis/pilot.py) and [matched trials](src/off_block_hessian/analysis/pilot_replay.py)                                                                      |
| Original and matched corrections (C, E, F)         | [Checkpoint contrasts](src/off_block_hessian/analysis/comparisons.py)                                                                                                                               |
| Evaluation on other batches (G)                    | [Transfer and batch choice](src/off_block_hessian/analysis/transfer.py)                                                                                                                             |
| Quadratic model (H)                                | [Signed scores and projection](src/off_block_hessian/analysis/quadratic.py)                                                                                                                         |
| Accuracy, acceptance and time (I, K.4)             | [Training records](src/off_block_hessian/analysis/profiles_training.py)                                                                                                                             |
| Block profiles and changes of partition (A, J)     | [Single merges](src/off_block_hessian/analysis/block_pairs.py), [profiles](src/off_block_hessian/analysis/profiles.py) and [joint uncertainty](src/off_block_hessian/analysis/profiles_crossing.py) |
| Agreement along the base step (K)                  | [First failure on the measured grid](src/off_block_hessian/analysis/quadratic_steps.py)                                                                                                             |
| Selection by mass (L)                              | [Loss reversals and bounds on the projected action](src/off_block_hessian/analysis/transfer_mass.py)                                                                                                |

The [design files](data/provenance/protocols/) specify the initial weights,
splits, training schedules and probe budgets. The 15 ResNet-50/Cars checkpoints
supplied the reference result. The comparison between the model and the measured loss at
the shorter length was then specified for 45 further checkpoints. The two
constructions in Tables F.1-F.5 use the same 60 checkpoints. For the early
contrasts we average steps 20 and 60 within each run and then average the
five runs within each configuration. Step 200 is reported separately.

For the mass rule, each construction has its own shorter matched length.
Only the coupling-ranked construction has measurements on the four other
batches. Among 32 checkpoints with a model-loss disagreement under both
rules on A, the remainder still won on B in six under the primary rule.
The model ranking comes from A. M was evaluated on A alone, so the possible
number of joint disagreements on B ranges from zero to six.

### Which checkpoints account for both results?

The full correction beat the remainder at 24 primary checkpoints. At 17 of
these, adding the off-block component to the K-FAC step alone raised the loss.
At 15, the remainder won at both matched lengths. How often did both observations
hold at the same checkpoint?

Run `make export-data OUT=runs/records` once from the source directory. The
following calculation uses `losses.csv` and the Python standard library. If
you downloaded the table separately, substitute its path below.

```python
import csv
from pathlib import Path

with Path("runs/records/losses.csv").open(newline="") as source:
    rows = [r for r in csv.DictReader(source) if r["draw"] == "P" and r["batch"] == "A"]

wins, isolated, matched = set(), set(), set()
eps = 0.0001
for row in rows:
    key = row["cell"], row["seed"], row["step"]
    full, rest = float(row["full"]), float(row["rest"])

    if rest - full <= eps:
        continue
    wins.add(key)
    if float(row["off"]) - float(row["base"]) > eps:
        isolated.add(key)

    if full - float(row["rest_F"]) > eps and float(row["full_B"]) - rest > eps:
        matched.add(key)

shared = isolated & matched
print(len(wins), len(isolated), len(matched), len(shared))
print(len({(cell, seed) for cell, seed, step in shared}))
```

Both conditions hold at 12 checkpoints in ten runs. The calculation uses the
proposed updates before the acceptance tests. For resampling by training run,
keep all three steps of each `(cell, seed)` together.

### Score a different length with the reduced model

Return to ResNet-18/CUB, run 105, step 20. Halve the full correction and keep the map
and base step. The Gram matrix accounts for the measured basis geometry.

```python
from pathlib import Path
import numpy as np

from off_block_hessian.analysis.quadratic import ReducedModel
from off_block_hessian.records.article import paired_states

systems = paired_states(Path.cwd(), "P", reduced=True)
r = systems["resnet18-cub", 105, 20]
G, H, s, h = (np.asarray(r[k]) for k in ("G", "H", "s", "h"))
model = ReducedModel(G, H, s, h, r["damping"])

half = np.asarray(r["x"]["full"]) / 2
print(model.scores(half))
```

The damped model predicts a change of −0.45438 from the K-FAC step. Removing
the explicit penalty gives −0.56682. To measure the actual cross-entropy, use
the [forward evaluation](#repeat-a-network-evaluation) below.

## Figures

Install pdfLaTeX, TikZ, PGFPlots 1.18 or later, `preview`, `lmodern` and the
AMS packages. We checked the figures with TeX Live 2025. Run `python3 reproduce.py runs/figures` from the source root.
The command uses the same calculation as `make reproduce`. Add `--tables-only`
to produce just the editable templates, coordinates and tables.

| Figure                                                         | File under `figures/` in the output directory |
| -------------------------------------------------------------- | --------------------------------------------- |
| 1 — two length constraints                                     | `geometry.pdf`                                |
| 2 — full minus remainder on A and B                            | `off-block-comparison-en.pdf`                 |
| A.1 — coupling and directed action                             | `action.pdf`                                  |
| E.1 — comparisons at two radii and with the transverse control | `paired-contrasts.pdf`                        |
| J.1 — change of partition                                      | `partition-crossing.pdf`                      |

Figure 1 is a geometric illustration. The [plot exporter](src/off_block_hessian/reporting/figures/article.py)
computes the remaining coordinates from measurements. The checkpoint tables
include the loss contrasts and their plotting coordinates. Figure A.1 uses
medians and quartiles over 450 refreshes per corrected method. The simultaneous
intervals in J.1 come from 360 paired probe observations.

## Work with one checkpoint

The **Off-block Hessian measurements for K-FAC steps** dataset contains the
observations as CSV tables and the reduced systems for P, S and M. Set
`MEASUREMENTS` to the directory containing `observations.zip` and
`reduced-systems.zip`. The following calculation uses NumPy and SciPy on the CPU:

```sh
off-block-hessian data project "$MEASUREMENTS" runs/projected
```

This reconstructs the projected fraction of the off-block action and checks
the signed quadratic contrasts at the shorter matched length for M. The article
uses the bounds available at the time. The direct calculation for M uses the
Gram matrices recovered subsequently from the saved factors. In the four cases with
overlapping bounds, the two rules selected the same pairs in the same order.
`mass-capture.csv` reports the original classification and the direct estimates
side by side. The absolute differences in those four cases are below 7 × 10⁻⁸.

### Repeat a network evaluation

Install the `measure` extra. Set `STATES` to a directory containing
`checkpoints.csv` from the **Network checkpoints and correction tensors**
dataset. The example uses just `resnet18-cub_105_20.zip` (2.19 GB). Save it
in the same directory. Allow temporary space for its largest member.

For a public file, you can have the SDK fetch the ZIP using the catalogue.
Set `RECORD` to the version's Zenodo record URL, including `/records/` and
the numeric identifier. If you already have the ZIP, start at `export ZIP`
below. For restricted files use the authorised download interface.

```sh
off-block-hessian data fetch "$STATES/checkpoints.csv" resnet18-cub 105 20 \
  --base-url "$RECORD" --output "$STATES"
```

```sh
export ZIP="$STATES/resnet18-cub_105_20.zip"
off-block-hessian data inspect "$ZIP" --draw P
off-block-hessian data export "$ZIP" runs/one

off-block-hessian data replay "$ZIP" --draw P --batch A
off-block-hessian data replay "$ZIP" --draw S --batch B3
off-block-hessian regenerate reduced "$ZIP" --draw M --output runs/mass.json
off-block-hessian regenerate corrections "$ZIP" --draw P --output runs/vectors.pt
```

`inspect` and `export` read the observations. `replay` restores the weights,
buffers and training modes, and measures all nine losses again. It reports
absolute errors on CPU by default. In our CPU run the largest absolute
difference from the saved losses was 4.77 × 10⁻⁷ for both P on A and S on B3.
This value describes those two examples. `--device cuda:0` selects a compatible GPU.
The coefficients and decisions belong to A even when evaluating B. M covers A only.
`reduced` recovers the small signed system; `corrections` solves from the saved
residual projections, lifts the results and constructs the transverse control.
It compares all four vectors with the originals, then saves them on the CPU.

We can now measure the loss at the half-length used in the
[quadratic example](#score-a-different-length-with-the-reduced-model):

```python
import os
from pathlib import Path
import torch

from off_block_hessian.experiments.checkpoint_data import evaluation
from off_block_hessian.records.checkpoints import Checkpoint

state = Checkpoint.open(Path(os.environ["ZIP"]))
vectors = torch.load("runs/vectors.pt", weights_only=True, map_location="cpu")
with evaluation(state) as trial:
    print(trial.loss(trial.d0 + 0.5 * vectors["full"]))
```

For this additional example, the CPU calculation gave a cross-entropy of
about 2.22260. The argument to `loss` is the entire displacement in the group order recorded in `state.pt`. In the same
context `cur = trial.curvature()` gives `cur.flat_grad` and
`cur.hvp(trial.d0)` at the unmodified weights. These derivative calculations
need substantially more memory than a forward evaluation.

### Recreate the tensors from the training inputs

Obtain the [source images and initial weights](data/README.md#data-sources-and-terms).
Set `CUB` to the directory containing `images/`, `images.txt`,
`image_class_labels.txt` and `train_test_split.txt`. Set `CACHE` to the Torch
cache containing `hub/checkpoints/resnet18-f37072fd.pth`. For ResNet-50 use
`hub/checkpoints/resnet50-11ad3fa6.pth` in the same cache.

The first command initialises the classifier to reproduce the sampler stream,
keeps the weights fixed and rebuilds A and B1-B4. For this single-checkpoint
comparison, `STATES` contains [the ZIP for step 20](#repeat-a-network-evaluation).

```sh
off-block-hessian regenerate batches resnet18-cub 105 --step 20 \
  --data-root "$CUB" --torch-home "$CACHE" --output runs/batches \
  --reference "$STATES"
```

`comparison.json` reports equality of ordered image IDs, source digests, labels
and image tensors. In a CPU check these matched for all 300 batches across the
20 trajectories. This check is independent of training arithmetic.

To regenerate all 15 batches for one run from the training inputs alone, use:

```sh
off-block-hessian regenerate batches resnet18-cub 105 \
  --data-root "$CUB" --torch-home "$CACHE" --output runs/all-batches
```

To compare all three steps, add `--reference "$STATES"` to this command.
That directory must contain the ZIPs for steps 20, 60 and 200.

To regenerate the weights, gradient, K-FAC step, subspaces and corrections,
start a **new training run**. Set `GPU` to one allocated CUDA device. Use a new
absolute output directory on a filesystem that supports hard links. The first
command starts from the original images and pretrained weights. The remaining
commands compare and package one of the three states it produces.

```sh
export CUDA_VISIBLE_DEVICES="$GPU" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS=0
OUT="$PWD/runs/cub-105"

off-block-hessian regenerate trajectory resnet18-cub 105 \
  --data-root "$CUB" --torch-home "$CACHE" --output "$OUT"

POINT="$OUT/resnet18-cub_105_20"
off-block-hessian regenerate compare "$ZIP" "$POINT" --output runs/comparison.json
off-block-hessian regenerate pack "$POINT" runs/resnet18-cub_105_20.zip
```

Each run takes 201 ordinary K-FAC steps and saves the state just before
updates 20, 60 and 200. For P and S separately, the run fixes the corrections
on A at all three checkpoints before evaluating them on B. M uses P's probe
layout and ranks pairs by mass. ResNet-50/Cars has P and S only. To reproduce
the design, run each of the four profiles once per seed from 101 to 105.
For the registered multi-run protocol see [Primary construction](#primary-construction).

`compare` aligns examples, parameters, buffers and group-major displacements.
It compares the induced maps in parameter space and reports relative errors
using the archived norm. If the ranks differ, the report lists both spectra and
the command returns a non-zero status. Numerical errors are descriptive.

### Pilot and CIFAR-100 tensors

The following commands **preview** the jobs. Append `--execute` to the chosen
command to train and measure with the installed package in separate processes.
Set `CARS` to the directory containing `cars_train/cars_train/` and
`car_devkit/devkit/cars_train_annos.mat`. Set `CIFAR` to the parent of
`cifar-100-python/`. For the pilot, `CACHE` holds the ResNet-50 weights
[described above](#recreate-the-tensors-from-the-training-inputs).
Use fresh absolute output paths. The pilot also needs hard links.

```sh
off-block-hessian regenerate auxiliary pilot --data-root "$CARS" \
  --torch-home "$CACHE" --output "$PWD/runs/pilot"

off-block-hessian regenerate auxiliary cifar --data-root "$CIFAR" \
  --output "$PWD/runs/cifar"
```

By default the pilot calibrates the endpoint repeatability floor at run 42,
step 60. To use the original floor, supply `--endpoint-thresholds`
with `endpoint-thresholds.json` from **Pilot calibration and controls**. That
calibration used a separate capture with the same seed and step. The three
step-600 reserve probes and the numerical repeat form a separate control set.
The residual comparison has its own calibration in either case.

The pilot captures steps 20, 60, 200 and 600 for runs 42-44. The first three
per run supply the nine states used for endpoint derivatives, fixed activation
decisions and the two residual constructions. For the historical basis
comparison, set `PILOT` to the directory containing `pilot.csv` and
`pilot_42_60.tar.zst` from the **Pilot tensors** dataset. Use GNU tar and
Zstandard to extract the archive into a fresh directory:

```sh
mkdir -p runs/saved-pilot
tar --zstd -xf "$PILOT/pilot_42_60.tar.zst" -C runs/saved-pilot

off-block-hessian measure basis --root "$PWD" --inputs runs/saved-pilot \
  --pilot-index "$PILOT/pilot.csv" --seed 42 --step 60 --output runs/basis.json
```

This last command uses one CUDA device. The index links the distributed JSON,
from which machine paths have been removed, to the original inventory. Use this
index for the distributed pilot states.

The CIFAR-100 jobs train ResNet-18 and Plain-18 from scratch for seeds 42-44.
The 100-epoch schedule saves epochs 0, 50 and 100; the 300-epoch schedule
saves every 25 epochs including zero. Keep the two schedules separate. For the
[partition comparison](#comparing-partitions-on-cifar-100) use the six final
states from the longer schedule. The CIFAR loader used two workers. The original
general configuration lists four; the regeneration jobs record the effective
count and run each seed and schedule in a separate process.

After extracting a pilot or CIFAR file, use
`off-block-hessian regenerate tensors ORIGINAL.pt REGENERATED.pt` to compare
the corresponding tensor values. For example, compare the same
`checkpoints/resnet18_seed42_ep0.pt` in the 300-epoch ZIP for seed 42 and in
`runs/cifar/epochs_300/seed_42/`. This reports an aggregate error over tensor
entries, ignoring non-tensor fields. For different pilot bases compare the
induced corrections and the corresponding losses.

## New measurements

Install the `measure` extra and prepare the [datasets and weights](data/README.md#data-sources-and-terms).
Keep input directories separate from the output. The examples below use
fresh subdirectories of `runs/` in the source directory. For a local-only run:

```sh
export OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS=0
export TORCH_HOME="$CACHE"
export OFF_BLOCK_HESSIAN_CARS_ROOT="$CARS"
```

Commands that support downloads accept `--allow-downloads` or inherit
`OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS=1`. For CIFAR use `--data-root "$CIFAR"`.
The independent `regenerate trajectory` and `regenerate auxiliary` routes use
local inputs. For pretrained decoders include the `llm` extra.

### Primary construction

The registered multi-run protocol uses `nvidia-smi` to record the GPU inventory
and hard links to write completed records. Check that both are available before
`inventory`. Set `GPU` to the allocated device. The recorded
runs used a Quadro RTX 6000. The largest recorded primary allocation was
19.61 GiB. Additional space is needed for model state, the saved subspace and
four prepared batches per checkpoint. For example, with `CUB` and `CACHE`
pointing to the CUB data and the Torch cache:

```sh
export CUDA_VISIBLE_DEVICES="$GPU" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

RUN=runs/primary/resnet18-cub
off-block-hessian measure directions --profile resnet18-cub --run "$RUN" \
  inventory --data-root "$CUB" --torch-home "$CACHE"
```

Use the same `--profile` and `--run` arguments before each action. The profiles
are `resnet50-cars`, `resnet18-cars`, `resnet18-cub` and `resnet50-cub`.
Use the [local files and cache](#recreate-the-tensors-from-the-training-inputs)
for the selected profile. CUB uses the 5,994 official training images.
Cars uses a fixed stratified
split of 6,442 training and 1,702 validation images.

1. Run `smoke --seed 9001 --steps 20 60` and then `freeze`. The technical run is excluded from all estimates.
2. For each seed 101-105, in order, use `capture --seed SEED --steps 20 60 200`. These are zero-based steps immediately after factor refresh and before the update.
3. Run `measure --seed SEED --phase A` followed by `measure --seed SEED --phase B` before advancing to the next seed. The trajectory itself follows ordinary K-FAC.
4. Run `verify`. For the combined analysis, use `off-block-hessian analyse matrix --cells runs/primary --output runs/matrix` after all four profiles have completed.

### New probes at saved checkpoints

Use `off-block-hessian measure sensitivity fingerprint --runs runs/primary`
to identify the four completed runs. Check that the input records are those
intended for the repeat. For a new series pass `--primary-sha256 HASH` with that
digest to **every** subsequent stage, including `resume` and `verify`. The
default identifies the original series.

Pass `--runs runs/primary --out runs/rebuilt` to each stage of
`off-block-hessian measure sensitivity`: `preflight`, `freeze`, `measure`,
then `verify`. Free space on the output volume must exceed 65 GiB at `freeze`.
For `measure` or `resume`, supply `--locks DIR`, an existing shared lock
directory for the allocated device. The device must be idle and expose
more than 23,000 MiB free before admission. Resume uses completed phase records
and preserves the subspace already built for a checkpoint. To analyse a
completed repeat use `off-block-hessian export --paired --root runs/rebuilt runs/comparison`.

### Selection by block mass

```sh
off-block-hessian analyse pairs --cells runs/primary --design runs/design
off-block-hessian measure mass preflight --runs runs/primary --design runs/design --out runs/mass
```

Next run the same `measure mass` command with `measure` and then `verify`
in place of `preflight`. Use `off-block-hessian analyse pairs --design runs/design --series runs/mass --out runs/pair-comparison`.
The mass rule ranks the 15 pairs by squared block norm and takes the top
three. The coupling rule takes at most three pairs above 0.1. All 15 enter
the off-block action in either construction. CUDA probe sequences depend on both the
seed and the shape of each random request. New primary measurements record
this layout. The mass run checks it and the coupling estimates before ranking.
The archived comparisons use the stored measurements. If a batch of probes
exhausts CUDA memory during accumulation, the estimator can retry that batch
once, with the original shape and an unchanged random stream. A failed draw,
a failed calibration product or a second memory failure stops the measurement.

### Other experiments

`measure pilot` exposes the endpoint-gradient and residual comparisons.
Use `analyse endpoints` to collect the verified endpoint records and
`analyse ablation` for the final residual runs. Both require explicit output
paths. `measure geometry` checks the stored factor geometry, and `measure basis`
re-evaluates the native and two double-precision representations for a pilot
checkpoint. These paths require the original saved states or factors.

`train compare` runs the training methods. For the validity study, run
`train validity --seeds 42 43 44 --step-source METHOD --output-dir DIR` once
for each of `kfac`, `sgd` and `adam`, choosing a different directory each time.
The K-FAC run with seed 42 alone is a separate repeat. `measure conditioning`
estimates the extreme eigenvalues and condition numbers.

For frozen decoders use `measure decoders --profile a3_llm` with cached model
weights and tokenisers. The profile uses four sequences for Qwen2.5-0.5B
and two for Llama-3.2-1B, each of length 128. `--hessian-batch-size` overrides
that choice for every model. The default `a3_toy` uses locally initialised models.
`analyse merge` combines compatible per-run files in a new file.

### CIFAR-100 profiles for Table 2

Table 2 combines two measurements. The first three rows use the initial,
midpoint and final weights from the 100-epoch schedule:

```sh
off-block-hessian train profiles --profile a1 --seeds 42 43 44 \
  --data-root "$CIFAR" --output-dir runs/cifar-100
```

The last two rows compare stage and layer partitions at the end of 300 epochs.
Table J.2 follows the training schedule using 100 probes. Table 2 uses a
separate measurement with **3,000 probes** on the final weights. Set `WEIGHTS`
to the directory containing the three `cifar100_300epochs_*.zip` files from
**CIFAR-100 weights**. Use `unzip` to extract just the six final state dictionaries:

```sh
mkdir -p runs
mkdir runs/cifar-final
for seed in 42 43 44; do
  unzip -q "$WEIGHTS/cifar100_300epochs_${seed}.zip" 'checkpoints/*_ep300.pt' -d runs/cifar-final
done
```

Set `CIFAR` to the parent of the extracted `cifar-100-python/` directory.
The full local CIFAR-100 distribution supplies the test batch for this run:

```sh
off-block-hessian train profiles --profile a1 --seeds 42 43 44 --epochs 300 \
  --checkpoint-epochs final --n-probes 3000 --granularity layer \
  --restore-checkpoints-dir runs/cifar-final --data-root "$CIFAR" \
  --output-dir runs/cifar-3000
```

The command measures the restored weights and writes `runs/cifar-3000/results.json`.
The recorded comparison uses the [original observations](data/reporting/exp8_a1_long_gran_m3000/results.json).
For the other image profiles use `train profiles` with the following options
and a fresh `--output-dir` for each run:

| Measurement                     | Options                                                                |
| ------------------------------- | ---------------------------------------------------------------------- |
| CIFAR-100 width and depth       | `--profile a1_width --seeds 42 43 44 --data-root "$CIFAR"`             |
| ImageNet-32, 30 epochs          | `--profile a1_imagenet32 --seeds 42 43 44` with both splits cached     |
| Stanford Cars at initialisation | `--profile a2 --seeds 42 43 44 45 46`                                  |
| Stanford Cars, finer partitions | `--profile a2 --seeds 42 43 44 --with-rank1 --granularity block layer` |

### Comparing partitions on CIFAR-100

The partition comparison uses the [same six final weights](#cifar-100-profiles-for-table-2)
and two disjoint batches from the CIFAR-100 test split. Run all stages from
the same directory. In Bash, prepare and check the input manifest first:

```bash
inputs=()
weights=runs/cifar-final/checkpoints

for seed in 42 43 44; do
  for model in resnet18 plain_resnet18; do
    inputs+=(--checkpoint "$seed:$model=$weights/${model}_seed${seed}_ep300.pt")
  done
done

off-block-hessian crossing verify --prepare --data-root "$CIFAR" \
  "${inputs[@]}" --output runs/partitions.json
off-block-hessian crossing verify --manifest runs/partitions.json --metadata-only
```

Use the same interpreter, installed sources, weights and data throughout.
After reviewing the inputs, set `CUDA_VISIBLE_DEVICES` to one allocated GPU and run:

```sh
off-block-hessian crossing measure --manifest runs/partitions.json \
  --output runs/partitions --execute-reviewed
off-block-hessian crossing analyse --manifest runs/partitions.json \
  --run-dir runs/partitions --output runs/intervals.json

off-block-hessian crossing verify --manifest runs/partitions.json \
  --run-dir runs/partitions --analysis runs/intervals.json --output runs/check.json
```

### Limits of a repeat

Each checkpoint stores the measured K-FAC step. Recomputing it requires the
running Fisher factors, which the optimiser builds during `regenerate trajectory`.
The factors in `corrections/` describe the subsequent Hessian correction map.

Training allowed non-deterministic CUDA kernels. Hardware, kernels and numerical
precision can affect activation decisions, gradients, selected pairs and later
weights even when the input batches agree. The separate 30-epoch comparison
records per-epoch outcomes and measurements at refreshes.
