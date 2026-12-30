# Reproducing the results

To [recalculate the tables](#tables) and [render the figures](#figures),
start with the [software archive](https://doi.org/10.5281/zenodo.25713358). It includes
the measurements you need. What you download next depends on the question:

- To [study the correction subspace](#work-with-one-checkpoint) on a CPU, use
  the two small ZIPs in [Measurements](https://doi.org/10.5281/zenodo.25713651). This record
  also contains the [CIFAR-100 weights](#cifar-100-profiles-for-table-2).
- To [measure loss at a new correction length](#repeat-a-network-evaluation),
  choose one of the [60 network checkpoints](https://doi.org/10.5281/zenodo.25717241).
- To [repeat the comparison of bases](#pilot-and-cifar-100-tensors), use one
  of the [nine pilot checkpoints](https://doi.org/10.5281/zenodo.25717233).

The checkpoint and pilot files require access approval. The [data guide](data/README.md#separate-datasets)
gives the filenames and download sizes. To regenerate a checkpoint from
scratch, start with the [original training inputs](#recreate-the-tensors-from-the-training-inputs).

## Installation and first check

The examples use Linux, Python 3.12 and GNU Make. We tested the offline
calculations with CPython 3.12.14 and 3.12.16.

**From Git:** run `export SOURCE="$PWD"` in the directory containing
`pyproject.toml`. Skip the unpacking step below.

**From Zenodo:** set `SOURCE_ZIP` to the absolute path of the software ZIP,
then unpack it and enter the source directory:

```sh
unset SOURCE
unpack=$(mktemp -d "$PWD/software.XXXXXXXX") &&
  unzip -q "$SOURCE_ZIP" -d "$unpack" &&
  cd "$unpack"/*/ &&
  test -f pyproject.toml && test -f data/SHA256SUMS &&
  export SOURCE="$PWD"
```

If extraction fails, check the ZIP and its location before installing.

Install with [uv](#install-with-uv) or [pip](#install-with-pip). Keep the environment active and
run the examples from `"$SOURCE"` unless indicated otherwise. Use absolute
paths for datasets and caches. Choose a new output directory for each run.

### Install with uv

[pyproject.toml](pyproject.toml) lists the dependencies and [uv.lock](uv.lock)
fixes their versions and file hashes. We used uv 0.13.7. Choose one command
below. Start with a fresh environment because `uv sync` removes packages
from `.venv` that fall outside the selected set.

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

Run these commands from the source directory, choosing a new output directory
for each calculation. The Python wheel supplies the library. The source archive
or checkout also contains `data/` and `figures/`. See the [data guide](data/README.md)
for the observation tables, reduced systems and original trial records.

| Command                                         | Output                                                        |
| ----------------------------------------------- | ------------------------------------------------------------- |
| `make tables OUT=runs/tables`                   | Table rows, numerical summaries and figure coordinates        |
| `make reproduce OUT=runs/article`               | The same files plus five vector PDFs                          |
| `make export-data OUT=runs/records`             | Individual observations, decisions and derived contrasts      |
| `off-block-hessian export --paired runs/paired` | Paired sensitivity results and an independent numerical check |

From another directory, run `off-block-hessian reproduce runs/tables --root "$SOURCE" --tables-only`
to read the same inputs and write the results to a new `runs/tables` there.

Open `tables.txt` to read the tables in article order. [The index](data/study/tables.csv)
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
The full correction gives lower loss at the proposed lengths, but the
remainder gives lower loss at both matched lengths.
We used the unrounded observations for all three comparisons.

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
splits, training schedules and probe budgets. We first measured 15 checkpoints
on ResNet-50/Cars. For the next 45, we specified in advance how to compare the
model prediction with the measured loss at the shorter length. Tables F.1–F.5
compare two constructions at the same 60 checkpoints. For the early contrasts
we average steps 20 and 60 within each run, then average the five runs within
each configuration. We report step 200 separately.

When comparing the two pair-selection rules, use each construction’s own
shorter matched length. At 32 checkpoints the model and the measured loss on A
favoured different directions under both rules. On B, the remainder still gave
lower mean loss at six of those checkpoints under the original coupling rule.
The model ranking comes from A. We evaluated the mass rule on A alone, so the
number of disagreements shared by both rules on B could be anywhere from zero
to six.

### Which checkpoints account for both results?

On the original minibatch, the full correction gave lower loss than the
remainder at 24 checkpoints. At 17 of the 24, adding the off-block component
to K-FAC alone raised the loss. At 15 of the 24, the remainder gave lower loss
at both matched lengths. How often did both observations hold at the same
checkpoint?

Use `losses.csv` from `make export-data OUT=runs/records` or download it from
[Measurements](https://doi.org/10.5281/zenodo.25713651) and substitute its path below. The
example uses the Python standard library.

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

What does the quadratic model predict if we halve the full correction but
keep the K-FAC step fixed? For ResNet-18/CUB, run 105, step 20, we can answer
this with the reduced system included in the software. Its Gram matrix accounts
for the lengths and relative orientations of the basis vectors.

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
AMS packages. We checked the figures with TeX Live 2025. From the source
directory, run `python3 reproduce.py runs/figures` or use `make reproduce`
with your chosen `OUT` directory. Add `--tables-only` to the Python command
if you want just the editable templates, coordinates and tables.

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
medians and quartiles over 450 refreshes per corrected method. To match the
label spacing in Supplement S1, set `inner xsep=4pt,inner ysep=4pt` in place
of `inner sep=1pt` in the label scope of `action.tex` before rendering. The
simultaneous intervals in J.1 come from 360 paired probe observations.

## Work with one checkpoint

You can study the effect of projecting the off-block contribution without
loading a network. To measure a new loss instead, skip to the
[network example](#repeat-a-network-evaluation).

The [measurements dataset](https://doi.org/10.5281/zenodo.25713651) contains the
observations as CSV tables and the reduced systems for P, S and M. Download
`observations.zip` (1,025,139 bytes) and `reduced-systems.zip` (5,281,442 bytes)
into a separate directory and keep them zipped. Set `MEASUREMENTS` to its
absolute path. With the base installation, the following calculation runs on
the CPU without images or checkpoint access:

```sh
off-block-hessian data project "$MEASUREMENTS" runs/projected
```

`projected-action.csv` shows how much of the off-block action lies in each
of the 165 subspaces. For the mass rule (M), `mass-contrast-check.csv` compares
the signed quadratic contrasts from the reduced model with the direct
measurements at the shorter matched length.

For M, the article reports bounds. We later recovered the Gram matrices from
the saved factors and calculated the fractions directly. `mass-capture.csv`
shows both results. In the four cases where the bounds overlapped, the two
rules selected the same pairs in the same order and the fractions differed
by less than 7 × 10⁻⁸.

### Repeat a network evaluation

Install the `measure` extra and request access to the
[network checkpoints](https://doi.org/10.5281/zenodo.25717241). For this example, download
`checkpoints.csv` and just one ZIP, `resnet18-cub_105_20.zip` (2,193,703,113
bytes, or 2.19 GB). Allow another 739 MB of temporary space for its largest
member. Set `STATES` to the absolute path of the directory containing both files.

The following check compares the size and SHA-256 of the ZIP with its entry
in `checkpoints.csv`, then verifies the files inside it:

```sh
export ZIP="$STATES/resnet18-cub_105_20.zip"
python - "$ZIP" "$STATES/checkpoints.csv" <<'PY'
import sys
from pathlib import Path
from off_block_hessian.records.checkpoints import Checkpoint, read_index

zip_path, index_path = map(Path, sys.argv[1:])
rows = [row for row in read_index(index_path) if row["filename"] == zip_path.name]
if len(rows) != 1 or zip_path.stat().st_size != rows[0]["bytes"]:
    raise ValueError("Missing index entry or ZIP size mismatch")
Checkpoint.open(zip_path, sha256=rows[0]["sha256"]).verify()
print("ZIP and members verified")
PY
```

Keep `ZIP` set in the same shell and use the file you downloaded from Zenodo.
The SDK’s `data fetch` command works only with publicly downloadable files.

```sh
off-block-hessian data inspect "$ZIP" --draw P
off-block-hessian data export "$ZIP" runs/one

off-block-hessian data replay "$ZIP" --draw P --batch A
off-block-hessian data replay "$ZIP" --draw S --batch B3
off-block-hessian regenerate reduced "$ZIP" --draw M --output runs/mass.json
off-block-hessian regenerate corrections "$ZIP" --draw P --output runs/vectors.pt
```

`inspect` and `export` read the saved observations. `replay` restores the
weights, buffers and training modes, then measures all nine losses again.
By default, `replay` runs on a CPU. The largest absolute difference from the
saved losses was 4.77 × 10⁻⁷ in each example (P on A and S on B3). Use
`--device cuda:0` to run on a GPU. Evaluations on B use the coefficients and
decisions from A. The mass rule covers A only.

For M, `regenerate reduced` recovers the signed reduced Hessian used to
score proposals. For P, `regenerate corrections` uses the absolute eigenvalues
and the saved residual projections to reconstruct the three corrections and
the transverse control. It compares all four vectors with the originals
before saving them on the CPU.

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

At half length we measured a cross-entropy of 2.22260 on the CPU. Pass the
entire displacement to `loss`, in the group order recorded in `state.pt`.
Within the same `with` block, `cur = trial.curvature()` gives access to
`cur.flat_grad` and `cur.hvp(trial.d0)` at the unmodified weights. These
derivative calculations need substantially more memory than a forward pass.

### Recreate the tensors from the training inputs

Obtain the [source images and initial weights](data/README.md#data-sources-and-terms).
Set `CUB` to the directory containing `images/`, `images.txt`,
`image_class_labels.txt` and `train_test_split.txt`. Set `CACHE` to the Torch
cache containing `hub/checkpoints/resnet18-f37072fd.pth`. For ResNet-50 use
`hub/checkpoints/resnet50-11ad3fa6.pth` in the same cache.

The first command initialises the classifier to reproduce the order in which
the sampler drew the images. It then rebuilds A and B1–B4 at fixed weights.
For this comparison, `STATES` contains [the ZIP for step 20](#repeat-a-network-evaluation).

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
absolute output directory on a file system that supports hard links. The first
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
the command returns a non-zero status. For equal ranks, use the reported
errors to judge how closely the two runs agree.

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

For runs 42–44 the pilot saves checkpoints at steps 20, 60, 200 and 600.
The first three steps in each run give the nine states used to study endpoint
derivatives, fixed activation decisions and the two residual constructions.
The three step-600 probes and the numerical repeat are separate controls.

By default the pilot estimates the repeatability threshold at run 42, step 60.
To reuse the original threshold, request access to the [pilot dataset](https://doi.org/10.5281/zenodo.25717233)
and pass the path to `endpoint-thresholds.json` with `--endpoint-thresholds`.
The original calibration used different weights at the same seed and step.
The residual comparison has its own calibration in either case.

To compare bases at the saved weights, download `pilot.csv` and
`pilot_42_60.tar.zst` (5,233,209,546 bytes, or 5.23 GB) from the pilot dataset.
Set `PILOT` to the absolute path of their directory. Compare the archive size
and SHA-256 with the entry in that `pilot.csv`. The software’s
`data/pilot/pilot.csv` contains measurements rather than archive checksums.

```sh
wc -c "$PILOT/pilot_42_60.tar.zst"
sha256sum "$PILOT/pilot_42_60.tar.zst"
```

Once both values match, extract the archive with GNU tar and Zstandard.
Allow a further 6.26 GB in a fresh directory and make one allocated CUDA
device visible for the basis comparison:

```sh
mkdir -p runs
mkdir runs/saved-pilot
tar --zstd -xf "$PILOT/pilot_42_60.tar.zst" -C runs/saved-pilot

off-block-hessian measure basis --root "$SOURCE" --inputs runs/saved-pilot \
  --pilot-index "$PILOT/pilot.csv" --seed 42 --step 60 --output runs/basis.json
```

The `--pilot-index` argument lets the software check the downloaded JSON
against the original record even though we removed machine-specific paths
from the distributed copy.

The CIFAR-100 jobs train ResNet-18 and Plain-18 from scratch for seeds 42–44.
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

Before running `inventory`, check that `nvidia-smi` is available and the
output file system supports hard links. Set `GPU` to the allocated device.
We used a Quadro RTX 6000 for these measurements. The largest GPU memory
allocation we recorded for the primary construction was 19.61 GiB. Allow
disk space for the model state, the subspace and four additional batches
at each checkpoint. For example, with `CUB` and `CACHE`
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
For Cars we used a fixed stratified split of 6,442 training and 1,702
validation images.

1. Run `smoke --seed 9001 --steps 20 60` and then `freeze`. The technical run is excluded from all estimates.
2. For each seed 101–105, in order, use `capture --seed SEED --steps 20 60 200`. These are zero-based steps immediately after factor refresh and before the update.
3. Run `measure --seed SEED --phase A` followed by `measure --seed SEED --phase B` before advancing to the next seed. The trajectory itself follows ordinary K-FAC.
4. Run `verify`. For the combined analysis, use `off-block-hessian analyse matrix --cells runs/primary --output runs/matrix` after all four profiles have completed.

### New probes at saved checkpoints

Use `off-block-hessian measure sensitivity fingerprint --runs runs/primary`
to identify the completed measurements for all four configurations. Check
that the fingerprint matches the series you want to repeat. The default
fingerprint identifies the original series. For a new series, pass its digest
as `--primary-sha256 HASH` at **every** stage, including `resume` and `verify`.

Run `off-block-hessian measure sensitivity` with `preflight`, `freeze`,
`measure` and `verify`, in that order. Pass `--runs runs/primary --out runs/rebuilt`
to each stage. You need more than 65 GiB of free disk space at `freeze`.
For `measure` and `resume`, set `--locks DIR` to an existing shared lock
directory for the allocated GPU. The GPU must be idle with more than
23,000 MiB of free memory.

`resume` keeps the completed phases and the subspace already built for each
checkpoint. To analyse a completed repeat, run
`off-block-hessian export --paired --root runs/rebuilt runs/comparison`.

### Selection by block mass

```sh
off-block-hessian analyse pairs --cells runs/primary --design runs/design
off-block-hessian measure mass preflight --runs runs/primary --design runs/design --out runs/mass
```

Repeat the `measure mass` command with `measure` and then `verify` in place
of `preflight`. To compare the results, run
`off-block-hessian analyse pairs --design runs/design --series runs/mass --out runs/pair-comparison`.

The mass rule ranks the 15 pairs by squared block norm and takes the top
three. The coupling rule takes at most three pairs above 0.1. All 15 enter
the off-block action in either construction.

CUDA probe sequences depend on both the seed and the shape of each random
request. Each new primary run records those shapes. Before ranking the pairs
by mass, the software checks both the shapes and the coupling estimates.
If a batch of probes exhausts CUDA memory during accumulation, the estimator
can retry that batch once with the same shape and random stream. A failed draw,
a failed calibration product or a second memory failure stops the measurement.

### Other experiments

`measure pilot` compares endpoint gradients and residuals. To collect the
results, use `analyse endpoints` for the verified endpoint measurements and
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
For the longer schedule, `phi` in `cifar.csv` uses 100 probes. Table J.2 uses
the 300-probe estimate at each checkpoint (`phi_by_probes["300"]` in
`results.json`). Table 2 uses a separate measurement with
**3,000 probes** on the final weights. Download the three
`cifar100_300epochs_*.zip` files (3.48 GB in total) and `cifar.csv` from the
[measurements dataset](https://doi.org/10.5281/zenodo.25713651). Set `WEIGHTS`
to the absolute path of the directory containing them. Use `unzip` to extract
just the six final state dictionaries into a fresh directory:

```sh
mkdir -p runs
mkdir runs/cifar-final
for seed in 42 43 44; do
  unzip -q "$WEIGHTS/cifar100_300epochs_${seed}.zip" 'checkpoints/*_ep300.pt' -d runs/cifar-final
done
```

Compare `sha256sum runs/cifar-final/checkpoints/*.pt` and the extracted file
sizes with the corresponding member rows in `cifar.csv`. Those hashes identify
the extracted files, not the ZIPs. If extracting full archives, use a separate
fresh directory for each: the two schedules share some member names.

Set `CIFAR` to the absolute path of the parent of the extracted
`cifar-100-python/` directory. The full local CIFAR-100 distribution supplies
the test batch for this run. With the `measure` extra installed and an allocated
CUDA device visible:

```sh
off-block-hessian train profiles --profile a1 --seeds 42 43 44 --epochs 300 \
  --checkpoint-epochs final --n-probes 3000 --granularity layer \
  --restore-checkpoints-dir runs/cifar-final --data-root "$CIFAR" \
  --output-dir runs/cifar-3000
```

The command measures the Hessian at the restored weights and writes
`runs/cifar-3000/results.json`.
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
