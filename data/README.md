# Data for the article

These data accompany _Do off-block Hessian terms help correct K-FAC steps?_
Run `make smoke` in the repository root to see one of the comparisons.
The SDK reads the study files directly from this directory. `make verify-data`
checks the inputs against the [reference inventory](SHA256SUMS) and reconciles
the observations, decisions and reduced systems by checkpoint.

## One checkpoint

`off-block-hessian inspect resnet18-cub 105 20` shows the losses for
ResNet-18 on CUB-200-2011, run 105, before update 20. The example appears in
Table E.4. Use `--draw S` or `--draw M` to change the construction.

The network, dataset, seed and update number together identify a checkpoint.
A run contributes three checkpoints. P and S are measurements at the same
weights. P ranks the block pairs by normalised coupling. S repeats that
calculation with new probes and new initial vectors for the basis. M ranks
pairs by squared block norm. M covers ResNet-18/Cars, ResNet-18/CUB and ResNet-50/CUB.

The construction batch is A. B1–B4 contain other training images, disjoint
from A and from one another within the checkpoint. Each evaluation uses the
batch-normalisation statistics of its own batch. To reproduce a preference
on B, average the four loss differences before comparing with the tolerance.
M was evaluated only on A.

| Field                 | Where the loss was measured                                                                             |
| --------------------- | ------------------------------------------------------------------------------------------------------- |
| `theta`               | The current weights                                                                                     |
| `base`                | After the K-FAC step                                                                                    |
| `full`, `rest`, `off` | After the base step plus the full, remainder or isolated off-block correction                           |
| `rest_F`              | Remainder direction at the original length of the full correction                                       |
| `full_B`              | Full direction at the original length of the remainder correction; the suffix denotes a length          |
| `ctrl_U`              | Transverse direction from the remainder, matching the full correction length and the full update length |
| `base_scaled`         | K-FAC alone, rescaled to the length of the complete corrected update                                    |

Subtracting `rest` from `full` gives the original loss contrast. A negative
value favours `full`. Differences of at most 0.0001 in absolute value are
unresolved in the main comparison. For `full`, `rest`, `rest_F` and `full_B`,
the complete step must be at most twice as long as the base step. The damped
quadratic score and the loss on A must each be at most the corresponding base
value. The three tests run in that order and allow equality. `off` and `ctrl_U`
are diagnostic comparisons.

After rejection the reported applied loss is `base` on the batch being
evaluated. This is the loss the fallback would have produced. The actual
training trajectory always continued with the original K-FAC step.

## Separate datasets

The repository includes the records for all the article tables and figures.
For further analyses, follow the dataset links in the GitHub release notes
to the corresponding records on Zenodo. Each index below lists the files in
one collection and the measurements they contain. Access to the network and
pilot tensors depends on the terms of each record.

| Collection                                 | Entry point                                                  | Unit of reuse                                                                    |
| ------------------------------------------ | ------------------------------------------------------------ | -------------------------------------------------------------------------------- |
| Off-block Hessian measurements             | `losses.csv`, `acceptance.csv`, `blocks.csv`, `geometry.csv` | One batch, proposal, group pair or construction                                  |
| Network checkpoints and correction tensors | `checkpoints.csv`                                            | One network state, all five batches and all available constructions              |
| Pilot tensors                              | `pilot.csv`                                                  | One early Cars state, both bases and activation diagnostics                      |
| Pilot calibration and controls             | `controls.csv`                                               | Separate calibration, preliminary runs, a numerical repeat and step-600 reserves |
| CIFAR-100 weights                          | `cifar.csv`                                                  | One training schedule and seed per ZIP, both architectures                       |

Join the first two collections by `cell,seed,step`. Add `draw` for a construction
and `batch` for an evaluation. For instance, `resnet18-cub_105_20.zip` contains
`corrections/M.pt`. Its small system is `M/resnet18-cub_105_20.json` inside
`reduced-systems.zip`. The corresponding raw observations use the same member
name in `observations.zip`. The latter two ZIPs contain 165 records each.

`make export-data` reconstructs the losses, decisions, applied losses, pair
scores, geometry, model scores and construction index in CSV form. Blank squared
norms for P and S mean that only normalised couplings were saved. All 15 pairs
contribute to the off-block action regardless of which supply basis vectors.
See [repeating a calculation](../REPRODUCTION.md#work-with-one-checkpoint) for
network evaluation, reconstruction from factors and new training runs.

## Where to find each measurement

The following paths are relative to `data/`. The [reader](../src/off_block_hessian/records/article.py)
indexes each JSON Lines file by the three fields in `key`: configuration,
seed and step. In P and S the `a` field contains the construction measurements
and `b` contains the transfer measurements. M contains `a` alone.

| File or directory                                                         | Contents                                                                                              |
| ------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| [P](directions/P.jsonl), [S](directions/S.jsonl), [M](directions/M.jsonl) | The 60 primary, 60 repeated and 45 mass-ranked constructions                                          |
| [Reduced systems](directions/reduced/)                                    | P and S: Gram matrices, signed Hessians, residual projections and coefficients in `system`            |
| [Trials](directions/trials.csv) and [gates](directions/gates.csv)         | Reference losses for 600 P/S evaluations and 480 decisions, including the values used for fallback    |
| [Primary captures](directions/primary/)                                   | Training input identities, original capture receipts and step identifiers                             |
| [Paired records](directions/paired/)                                      | Input identities, proposal times, transfer checks and completion records by trajectory                |
| [Mass selection](directions/mass/)                                        | Pairing with P, the selection rule, readback receipts, probe traces and reference tables              |
| [Pilot](pilot/)                                                           | Endpoint derivatives, gradient refreshes, matched lengths, basis comparisons and the tensor inventory |
| [Merge inputs](study/merge-inputs.tsv)                                    | Network snapshots and scientific fields used to compare group mergers                                 |

The **pilot** used training seeds 42–44. Each checkpoint has two constructions,
labelled `primary` and `sensitivity`. The four main configurations used seeds
101–105. In both studies, checkpoints from the same training run form a group.

| Other measurements                                                 | Source                                                                                                                              |
| ------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| Training accuracy, cost and correction decisions for seven methods | [Training records](reporting/exp7/results.json) and [900 proposals at basis refreshes](tables/proposal-decomposition.jsonl)         |
| Endpoint gradients, fixed activation decisions and repeatability   | [Pilot losses](reporting/causal_pilot/results.json) and [derivative checks](records/pilot-checks.jsonl)                             |
| Original scales and matched pairs                                  | [486 candidate evaluations](tables/residual-ablation.jsonl) and [basis geometry](reporting/residual_basis_geometry/results.json)    |
| Changes of partition at fixed CIFAR-100 weights                    | [360 paired observations](records/crossing-pairs.jsonl) and [12 summaries](tables/crossing-summary.jsonl)                           |
| Image networks and decoder profiles                                | [Block measurements](tables/phi.jsonl), from `reporting/exp8*/` and `reporting/exp9*/`                                              |
| Spectra and agreement along a step                                 | [Conditioning](tables/conditioning.jsonl) and [loss curves](tables/validity.jsonl), from `reporting/exp10/` and `reporting/exp11*/` |

The seed-42 K-FAC repeat in `exp11_kfac_seam` is separate from the three
runs used for the main estimates. A null value indicates an unavailable or
inapplicable quantity. JSON Lines exports preserve non-finite observations
using a `nonfinite` tag. The original training summaries also use the `NaN`
and `Infinity` tokens accepted by Python's JSON reader.

[Table index](study/tables.csv) · [Study design](study/comparisons.csv) ·
[Reproduction guide](../REPRODUCTION.md)

## Data sources and terms

The [data licence](LICENSE) covers the authors' measurements. To train
networks, obtain [Stanford Cars](https://www.kaggle.com/datasets/eduardo4jesus/stanford-cars-dataset),
[CUB-200-2011](https://data.caltech.edu/records/65de6-vp158),
[CIFAR-10 and CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) and any
required pretrained weights from their providers under the applicable terms.
The ImageNet-32 profile uses the downsampled ImageNet training and validation
splits from the local `benjamin-paine/imagenet-1k-32x32` dataset cache. Frozen decoder measurements require the
weights and tokenisers for Qwen2.5-0.5B and Llama-3.2-1B under their own licences.
CUB permits non-commercial research and educational use. Some CUB images may
also occur in ImageNet. The software and compact dataset supply numerical
measurements. The separate network and pilot archives include transformed
images and fine-tuned weights. The source providers' terms govern the use
and redistribution of those inputs.

## Measurement history

The [four study designs](provenance/protocols/) give the training inputs,
model settings and schedules. The **Off-block Hessian measurements for K-FAC steps** dataset
preserves the original dated specifications in `study-design.zip`, under
`protocols/`. The [source inventory](provenance/provenance.json) identifies
those documents by digest and distinguishes them from later editorial versions.
The 120 P/S observations and reduced systems agree with the originals.
The [pilot protocol](pilot/protocol.json) retains the wording and settings
recorded when the basis comparison was specified.

The [preliminary damping comparison](study/damping.json) comes from the
surviving laboratory summary. For two settings the fraction of positive
model scores exceeded one fifth. The remaining setting has recorded ratios
of actual to predicted reduction. `summary.json` reports the decision under
`supporting.damping_screen`.

A technical attempt at mass selection failed the comparison of probe estimates.
The [diagnostic records](directions/mass/checks/) preserve the failed attempt
separately from the 45 accepted measurements. The first 31 measurements stood;
the [probe traces](directions/mass/traces.jsonl) cover the remaining 14. The
immediate cause of the drift remains unknown.

## Spectral diagnostics

In the step-validity records, `sharpness.lambda_max` is an extremal estimate.
`sharpness.curv_vmax` is the Rayleigh quotient of the direction used for the
auxiliary loss curve. These can differ, even when the Lanczos residual is
small. For instance, at step 200 of K-FAC run 43 they are 68.91 and 59.68.
Use the recorded quotient when interpreting `curve_vmax`. The base-step
comparisons use `curve_d0`; the spectral columns in Table K.2 use the
extremal estimates.
