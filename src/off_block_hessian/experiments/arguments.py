"""Parse measurement options before importing PyTorch or initialising a device."""

import argparse
from pathlib import Path

from .cli import add_device_args
from .config import HF_BATCH_SIZES, Exp8Config, Exp9Config
from .levels import LEVELS


def training_comparison(parser: argparse.ArgumentParser) -> None:
    """Register the classification task, training budget and correction controls."""
    add_device_args(parser)

    description = "b1: fine-tune ResNet-50 on Stanford Cars; b1_mlp: train an MLP on synthetic data."
    parser.add_argument(
        "--profile", default="b1", choices=["b1", "b1_mlp"], help=description
    )

    datasets = ["stanford_cars", "cifar10", "cifar100", "imagenet32", "synthetic"]
    parser.add_argument("--dataset", choices=datasets)
    parser.add_argument("--model", choices=["resnet50", "resnet18", "mlp"])
    parser.add_argument("--methods", nargs="+")

    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)

    parser.add_argument("--tau", type=float)
    parser.add_argument("--overlay-rank", type=int)
    parser.add_argument(
        "--damping", type=float, help="Initial shared Tikhonov damping."
    )

    parser.add_argument(
        "--damping-adapt",
        action="store_true",
        help="Adapt damping using the base step's actual-to-predicted reduction.",
    )

    parser.add_argument("--measure-period", type=int)

    parser.add_argument("--target-acc", type=float)
    parser.add_argument(
        "--tr-ratio", type=float, help="Maximum step norm relative to the base norm."
    )
    parser.add_argument("--max-steps", type=int, help="Stop after this many updates.")


_TRAINED_PROFILES = {
    "a1": Exp8Config.a1_from_scratch,
    "a1_width": Exp8Config.a1_width,
    "a1_imagenet32": Exp8Config.a1_imagenet32,
}

IMAGE_PROFILES = {**_TRAINED_PROFILES, "a2": Exp8Config.a2_pretrained}


def block_profiles(parser: argparse.ArgumentParser) -> None:
    """Register architecture, checkpoint and probe options."""
    add_device_args(parser)

    description = (
        "a1: ResNet-18 and Plain-18 on CIFAR-100; a1_width: vary width "
        "and depth; a1_imagenet32: compare skips on ImageNet-32; a2: pretrained "
        "ResNet-50 with a new Stanford Cars classifier before fine-tuning."
    )

    parser.add_argument(
        "--profile", default="a1", choices=list(IMAGE_PROFILES), help=description
    )

    datasets = ["cifar100", "cifar10", "imagenet32", "stanford_cars"]
    archs = ["resnet18", "resnet18_w0.5", "resnet18_w2.0"]
    archs.extend(["resnet34", "plain_resnet18", "resnet50"])

    parser.add_argument("--dataset", choices=datasets)
    parser.add_argument("--archs", nargs="+", choices=archs)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--batch-size", type=int)

    parser.add_argument("--n-probes", type=int)
    parser.add_argument("--hessian-batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-steps", type=int, help="Stop after this many updates.")

    parser.add_argument(
        "--checkpoint-epochs", nargs="+", help="Use init, mid, final or epoch numbers."
    )

    parser.add_argument(
        "--save-checkpoints",
        action="store_true",
        help="Save the measured weights under <output-dir>/checkpoints/.",
    )

    parser.add_argument(
        "--restore-checkpoints-dir",
        metavar="DIR",
        help="Measure the saved weights in DIR/checkpoints/.",
    )

    parser.add_argument(
        "--probe-sweep", type=int, nargs="+", help="Repeat Phi at each probe count."
    )

    parser.add_argument(
        "--with-rank1",
        action="store_true",
        help="Estimate the largest eigenvalue and rank-one Phi by Lanczos.",
    )

    granularity_help = "Also measure Phi and diagonal norms at these partition levels."
    parser.add_argument(
        "--granularity", nargs="+", choices=list(LEVELS), help=granularity_help
    )


def step_validity(parser: argparse.ArgumentParser) -> None:
    """Register trajectory and model-error options."""
    add_device_args(parser)
    description = (
        "b1: pretrained ResNet-50 on Stanford Cars; b1_mlp: synthetic classification."
    )

    parser.add_argument(
        "--profile", default="b1", choices=["b1", "b1_mlp"], help=description
    )

    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--batch-size", type=int, help="Training and probe batch size.")
    parser.add_argument("--damping", type=float, help="Fixed K-FAC and model damping.")

    probe_help = "Probe before each selected update and stop after the last one."
    parser.add_argument("--probe-steps", type=int, nargs="+", help=probe_help)

    parser.add_argument(
        "--tolerance",
        type=float,
        help="Maximum relative error throughout the valid prefix.",
    )

    parser.add_argument("--n-lanczos-iter", type=int)

    source_help = (
        "K-FAC, unit negative gradient (sgd) or Adam with accumulated moments."
    )

    parser.add_argument(
        "--step-source", default="kfac", choices=("adam", "kfac", "sgd"), help=source_help
    )


def conditioning(parser: argparse.ArgumentParser) -> None:
    """Register architecture, training and spectrum options."""
    add_device_args(parser)
    description = (
        "mlp: exact activation spectra; resnet18: matrix-free parameter spectra."
    )

    parser.add_argument(
        "--part", nargs="+", choices=["mlp", "resnet18"], help=description
    )

    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--width", type=int)

    parser.add_argument("--lambdas", type=float, nargs="+")
    parser.add_argument("--n-lanczos-iter", type=int)
    parser.add_argument("--n-probes", type=int)
    parser.add_argument("--hessian-batch-size", type=int)


def basis_replay(parser: argparse.ArgumentParser) -> None:
    """Select a stored checkpoint and optionally restrict the subspace draws."""
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--pilot-index", type=Path, help="pilot.csv for published records")
    parser.add_argument("--output", type=Path, required=True)

    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--draw", choices=("primary", "sensitivity"))

    parser.add_argument(
        "--smoke", action="store_true", help="Check anchors in reverse order"
    )


def decoder_profiles(parser: argparse.ArgumentParser) -> None:
    """Register decoder, token batch and coupling options."""
    add_device_args(parser)
    models = ", ".join(Exp9Config.a3_llm().models)
    description = f"a3_toy: local decoders; a3_llm: pretrained decoders ({models})."

    parser.add_argument(
        "--profile", default="a3_toy", choices=["a3_toy", "a3_llm"], help=description
    )

    parser.add_argument(
        "--models", nargs="+", help="Toy presets or Hugging Face model IDs"
    )

    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--n-probes", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"])

    budgets = ", ".join(f"{name}: {size}" for name, size in HF_BATCH_SIZES.items())
    parser.add_argument(
        "--hessian-batch-size", type=int,
        help=f"Override the sequence count for all models (a3_llm defaults: {budgets}).",
    )

    parser.add_argument("--attn-granularity", choices=["qkv", "block"])

    parser.add_argument(
        "--coupling-band",
        type=int,
        help="Maximum block distance for pairs in different layers.",
    )
