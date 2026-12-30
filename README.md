# Do off-block Hessian terms help correct K-FAC steps?

Code and data for the article by **Maxim Bolshim and Alexander Kugaevskikh**.

[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25713358.svg)](https://doi.org/10.5281/zenodo.25713358)

[Reproduce the results](#reproduce-the-results) · [Experimental data](#experimental-data) · [Reproduction guide](REPRODUCTION.md) · [Citation](#citation)

## Overview

Changing the weights of a feature extractor can alter the gradient of the loss
with respect to the classifier weights. The off-block terms of the loss Hessian
describe these interactions between groups of parameters.

K-FAC uses an approximation to the Fisher matrix to choose the initial step.
Can we use the off-block terms of the Hessian to improve that step?

At the K-FAC step we compute the gradient of a damped quadratic model. We
call this gradient the residual. Applying a linear map to the residual gives
the full correction. Removing the off-block contribution before applying
the same map gives the remainder. Both corrections use the same subspace,
built from selected off-diagonal Hessian blocks. Their difference is the
off-block component.

Consider ResNet-18 on CUB-200-2011 at step 20 of run 105 (Supplement S1, Table E.4).
The K-FAC step brought the cross-entropy to 2.54388. Adding the off-block component
raised it to 2.58753. With the remainder already in place, adding **the same vector**
lowered the loss from 1.99131 to 1.96681.

Was the full correction pointing in a better direction? We kept the direction of the
remainder and increased its length by 15.6% to match the full correction. The loss
fell to 1.92265, below that of the full correction. Shortening the full correction to
the original length of the remainder gave the same ordering.

We compared the proposed updates before acceptance at 60 checkpoints from
20 runs of ResNet-18 and ResNet-50 on Stanford Cars and CUB-200-2011. The full
correction gave lower loss than the remainder on the original minibatch at
24 checkpoints. At 17 of these, the off-block component raised the loss on its
own. At 15 of the 24, the remainder gave lower loss at both matched lengths.

In 14 of the 24 cases the full correction also improved on K-FAC. On four other
training minibatches, mean loss favoured the full correction over both
alternatives at 15 checkpoints. Only three of the original 14 retained this
advantage.

## Installation

Both this repository and the [software archive](https://doi.org/10.5281/zenodo.25713358)
include the measurements for every table and figure. On Linux with Python 3.12,
GNU Make and uv, start in the directory containing `pyproject.toml`:

```sh
uv sync --locked
. .venv/bin/activate
make smoke
```

This installs the project, NumPy and SciPy at the versions in [uv.lock](uv.lock).
The [installation guide](REPRODUCTION.md#installation-and-first-check) also covers
pip, the full PyTorch environment and how to check the installation.

`make smoke` prints the losses from the example above. From the same directory,
use Python to see how the effect of the off-block component depends on where
you add it, then compare the corrections at the same length:

```python
from pathlib import Path
from off_block_hessian.analysis.transfer import checkpoints
from off_block_hessian.records.article import paired_states

states = checkpoints(paired_states(Path.cwd(), "P"))
point = states["resnet18-cub", 105, 20]
a = point.a.loss

print(a["off"] - a["base"])
print(a["full"] - a["rest"])
print(a["full"] - a["rest_F"])
```

The off-block component raises the loss by 0.04365 on its own and lowers it
by 0.02451 when added to the remainder. At the same correction length, the
full correction gives a loss 0.04416 higher than the rescaled remainder.

What happens on other images? Replace `point.a.loss` with `point.b` to use
the mean loss on four further training minibatches (B1–B4). The mean difference
`full` minus `rest` changes sign to +0.02775. The updates stay fixed; the images
and batch-normalisation statistics change.

## Reproduce the results

```sh
make verify-data
make tables OUT=runs/tables
```

Open `runs/tables/tables.txt` for the four tables in the article and the 45 in
Supplement S1. Table 3 compares isolated and conditional effects in the pilot
and both main constructions. Table E.4 gives the individual loss differences.
The [table index](data/study/tables.csv) lists the corresponding TeX files.
Use `make reproduce OUT=runs/article` to include the [five PDF figures](REPRODUCTION.md#figures).

## Experimental data

The [checkpoint measurements](data/directions/) and [pilot observations](data/pilot/)
ship with the software. The base installation computes tables and figure
coordinates on a CPU. `make export-data OUT=runs/records` writes
`runs/records/losses.csv`. Each row gives the losses of nine proposed or
reference updates on one minibatch. A negative value of `full` minus `rest`
favours the full correction.

Use `cell`, `seed` and `step` to find the same network state across constructions.
P selects block pairs by normalised coupling. S repeats P at the same weights
with new random probes and starting vectors. M selects pairs by squared block
norm at 45 of the 60 checkpoints. P and S cover the construction batch A and
four further training batches B1–B4. M covers A only.

Did the two effects in the opening example occur together elsewhere?
Use `losses.csv` to [find the checkpoints](REPRODUCTION.md#which-checkpoints-account-for-both-results)
where the off-block component raised the loss on its own and matching the
correction lengths reversed the ranking.

You can also [predict the effect of halving a correction](REPRODUCTION.md#score-a-different-length-with-the-reduced-model)
with the reduced model. To measure the loss at that length, you need the
weights and the minibatch.

| Calculation | Where to get the data |
| --- | --- |
| [Calculate how much of the off-block action lies in the subspace](REPRODUCTION.md#work-with-one-checkpoint) | [Measurements](https://doi.org/10.5281/zenodo.25713651): `observations.zip` and `reduced-systems.zip` |
| [Measure loss at a different correction length](REPRODUCTION.md#repeat-a-network-evaluation) | [Network checkpoints](https://doi.org/10.5281/zenodo.25717241): `checkpoints.csv` and one ZIP |
| [Compare two bases for the same subspace](REPRODUCTION.md#pilot-and-cifar-100-tensors) | [Pilot measurements and controls](https://doi.org/10.5281/zenodo.25717233): `pilot.csv` and one archive; `controls.csv` lists the separate checks |
| [Compare partitions of the Hessian](REPRODUCTION.md#comparing-partitions-on-cifar-100) | [CIFAR-100 weights](https://doi.org/10.5281/zenodo.25713651): `cifar.csv` and the three 300-epoch ZIPs |

The [data guide](data/README.md#separate-datasets) shows which files to
download from each of the three datasets and how to match their records.
Access to the network checkpoints and pilot files is restricted. The original
providers’ terms apply to the images and weights.

To [regenerate the tensors](REPRODUCTION.md#recreate-the-tensors-from-the-training-inputs),
start with the training images and initial weights. `regenerate batches`
recreates the minibatches on CPU. `regenerate trajectory` runs K-FAC and
constructs the corrections on a GPU.

## Compare the recorded proposals

The commands below use the base installation and the included measurements.

| Task                                                                            | Command                                                  | Result                                      |
| ------------------------------------------------------------------------------- | -------------------------------------------------------- | ------------------------------------------- |
| Inspect [one checkpoint](REPRODUCTION.md#check-one-result)                      | `off-block-hessian inspect resnet18-cub 105 20`          | Full-precision losses on A and B1–B4        |
| Inspect the second construction                                                 | `off-block-hessian inspect resnet18-cub 105 20 --draw S` | The second construction at the same weights |
| Inspect the [mass-ranked construction](REPRODUCTION.md#selection-by-block-mass) | `off-block-hessian inspect resnet18-cub 105 20 --draw M` | Mass-ranked proposals on A                  |
| Compare P with S                                                                | `off-block-hessian export --paired runs/paired`          | Paired outcomes, model checks and a report  |

For [new measurements](REPRODUCTION.md#new-measurements), run
`uv sync --locked --extra measure` or `python -m pip install '.[measure]'`,
depending on how you installed the software. The guide describes the
[primary construction](REPRODUCTION.md#primary-construction), the
[repeat at saved checkpoints](REPRODUCTION.md#new-probes-at-saved-checkpoints)
and the [CIFAR-100 comparison in Table 2](REPRODUCTION.md#cifar-100-profiles-for-table-2).

## Repository structure

| Path                                                                       | Contents                                                                                                                                                                                               |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [`src/off_block_hessian/hessian/`](src/off_block_hessian/hessian/)         | Hessian products, block norms and spectra                                                                                                                                                              |
| [`src/off_block_hessian/corrections/`](src/off_block_hessian/corrections/) | Fisher preconditioners and correction maps                                                                                                                                                             |
| [`src/off_block_hessian/experiments/`](src/off_block_hessian/experiments/) | Training and measurements at saved weights                                                                                                                                                             |
| [`src/off_block_hessian/records/`](src/off_block_hessian/records/)         | Reading and checking measurements                                                                                                                                                                      |
| [`src/off_block_hessian/analysis/`](src/off_block_hessian/analysis/)       | [Matched comparisons](src/off_block_hessian/analysis/comparisons.py), [batch transfer](src/off_block_hessian/analysis/transfer.py) and [quadratic scores](src/off_block_hessian/analysis/quadratic.py) |
| [`src/off_block_hessian/reporting/`](src/off_block_hessian/reporting/)     | Tables, figures and numerical exports                                                                                                                                                                  |
| [`data/`](data/README.md)                                                  | Study design, observations and reduced models                                                                                                                                                          |
| [`tests/`](tests/)                                                         | Numerical and functional tests                                                                                                                                                                         |

## Development

For development, add the measurement and test dependencies:

```sh
uv sync --locked --extra measure --extra dev
. .venv/bin/activate
make check PYTHON=python
```

`make check` runs Ruff, mypy and the CPU tests. For a pip environment,
`make install PYTHON=python` installs the same extras from [pyproject.toml](pyproject.toml).
`make release` builds a local source ZIP in `build/sdk/release/`.

## Citation

Cite [this software release](https://doi.org/10.5281/zenodo.25713358) and each
dataset you use. The [series DOI](https://doi.org/10.5281/zenodo.23914947)
identifies all releases. The [preprint](https://arxiv.org/abs/2611.01335)
describes an earlier stage of the study.

```bibtex
@software{bolshim2026offblockhessian,
  title     = {Do off-block {Hessian} terms help correct {K-FAC} steps?},
  author    = {Bolshim, Maxim and Kugaevskikh, Alexander},
  year      = {2026},
  version   = {4.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25713358}
}
```

Machine-readable citation: [CITATION.cff](CITATION.cff).

## Licence

[MIT](LICENSE) covers the code and the authors' [experimental records](data/LICENSE).
See [data sources and terms](data/README.md#data-sources-and-terms) for third-party
inputs.
