"""Training, Hessian and experiment presets."""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass
class TrainingConfig:
    """Optimiser and data-loading options for a training run."""

    lr: float = 0.01
    batch_size: int = 128

    epochs: int = 50
    seeds: list[int] = field(default_factory=lambda: [42, 43, 44, 45, 46])

    optimizer: str = "sgd"
    momentum: float = 0.9
    weight_decay: float = 1e-4
    scheduler: str = "cosine"  # "none" | "cosine"

    # Training and curvature measurement can request determinism separately.
    deterministic: bool = True

    # A step budget ends training before the epoch budget is exhausted.
    max_steps: int | None = None


@dataclass
class HessianConfig:
    """Set the sampling and power-iteration budgets for block measurements."""

    mode: str = "exact"
    n_probes: int = 30
    n_power_iter: int = 20
    hessian_batch_size: int = 32


def _comparison_methods() -> list[str]:
    """List the first- and second-order methods in the default comparison order."""
    return [
        "sgd", "adam", "kfac", "ekfac",
        "kfac+overlay", "ekfac+overlay", "newton_cg",
    ]


def _comparison_training() -> TrainingConfig:
    """Set the batch and epoch budgets for the optimiser comparison."""
    return TrainingConfig(
        lr=0.01, batch_size=64, epochs=30,
        optimizer="sgd", momentum=0.9, weight_decay=1e-4, scheduler="cosine",
    )


@dataclass
class Exp7Config:
    """Compare training with K-FAC, EKFAC and low-rank off-block corrections."""

    dataset: str = "stanford_cars"
    num_classes: int = 196
    model: str = "resnet50"

    pretrained: bool = True
    image_size: int = 224
    augment: bool = True

    tau: float = 0.1  # Only pairs with coupling strictly above tau qualify.
    overlay_rank: int = 4  # Maximum rank per selected pair.
    overlay_n_power_iter: int = 8  # Power iterations per pair.
    overlay_max_pairs: int = 3  # Keep the strongest eligible pairs at each refresh.

    # Reuse pair selection, subspaces and reduced Hessians between refreshes.
    measure_period: int = 20

    # Use separate probe budgets for online selection and checkpoint measurements.
    coupling_n_probes_online: int = 10
    coupling_n_probes: int = 30

    # Bound the correction norm relative to the base K-FAC step.
    tr_ratio: float = 2.0

    # Share one damping scalar across the provider, reduced solve and exact-HVP safeguard.
    damping: float = 1.0

    # Adapt damping using the ratio of actual to predicted base-step reduction.
    damping_adapt: bool = False
    damping_factor: float = 2.0
    damping_bounds: tuple[float, float] = (1e-3, 1e3)

    # Refresh factors periodically; use a fresh gradient at every step.
    kfac_refresh_period: int = 20
    hessian_batch_size: int = 32

    # The Monte Carlo Fisher uses one sampled label per example; type-2 uses every class.
    fisher_type: str = "mc"

    # EKFAC amortises the eigendecomposition over multiple steps.
    ekfac_refresh_period: int = 10

    methods: list[str] = field(default_factory=_comparison_methods)

    target_acc: float = 0.9  # Validation accuracy used to measure time to target.

    training: TrainingConfig = field(default_factory=_comparison_training)

    @classmethod
    def b1_cars(cls) -> Exp7Config:
        """Fine-tune an ImageNet-pretrained ResNet-50 on Stanford Cars."""

        methods = [
            "kfac", "kfac+overlay", "sgd", "newton_cg",
            "adam", "ekfac", "ekfac+overlay",
        ]
        base = cls(methods=methods)

        return replace(
            base,
            training=replace(base.training, seeds=[42, 43, 44], deterministic=False),
        )

    @classmethod
    def b1_mlp(cls) -> Exp7Config:
        """Compare optimisers on a synthetic MLP with full-rank factors."""

        training = TrainingConfig(
            lr=0.05, batch_size=256, epochs=20,
            optimizer="sgd", momentum=0.9, weight_decay=1e-4, scheduler="cosine",
        )

        # Fresh factors avoid unstable steps with stale curvature estimates.
        return cls(
            dataset="synthetic", num_classes=10, model="mlp",
            pretrained=False, augment=False,

            damping=0.1, target_acc=0.7,
            kfac_refresh_period=1, ekfac_refresh_period=1, training=training,
        )


@dataclass(frozen=True)
class DirectionProfile:
    """Identify a fine-tuning configuration and its pretrained weights."""

    model: str
    dataset: str

    def __post_init__(self) -> None:
        """Check that the model and dataset have a supported pairing."""
        models = ("resnet18", "resnet50")
        datasets = ("stanford_cars", "cub_200_2011")
        if self.model not in models or self.dataset not in datasets:
            raise ValueError("unsupported direction profile")

    @property
    def data_key(self) -> str:
        """Return the dataset abbreviation used in measurement records."""
        return "cars" if self.dataset == "stanford_cars" else "cub"

    @property
    def name(self) -> str:
        """Combine the model and dataset into a configuration key."""
        return f"{self.model}-{self.data_key}"

    @property
    def num_classes(self) -> int:
        """Return the number of outputs of the replacement classifier."""
        return 196 if self.data_key == "cars" else 200

    @property
    def train_size(self) -> int:
        """Return the size of the training split."""
        return 6442 if self.data_key == "cars" else 5994

    @property
    def steps_per_epoch(self) -> int:
        """Return the number of complete batches per epoch."""
        return self.train_size // 64

    @property
    def weights(self) -> str:
        """Return the pretrained weight revision for the model."""
        return "IMAGENET1K_V1" if self.model == "resnet18" else "IMAGENET1K_V2"

    @property
    def weight_sha256(self) -> str:
        """Return the checksum of the pretrained weights."""
        if self.model == "resnet18":
            return "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
        return "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"

    @property
    def checkpoint(self) -> str:
        """Return the cache filename for the pretrained checkpoint."""
        return f"{self.model}-{self.weight_sha256[:8]}.pth"

    @property
    def parameters(self) -> int:
        """Count the trunk parameters and the replacement classifier."""
        trunk, width = (
            (11_176_512, 512) if self.model == "resnet18" else (23_508_032, 2048)
        )

        return trunk + (width + 1) * self.num_classes


def _direction_profiles() -> dict[str, DirectionProfile]:
    """Register the two backbone depths crossed with both fine-tuning datasets."""
    profiles = {}

    for model in ("resnet50", "resnet18"):
        for dataset in ("stanford_cars", "cub_200_2011"):
            profile = DirectionProfile(model, dataset)
            profiles[profile.name] = profile

    return profiles


DIRECTION_PROFILES = _direction_profiles()

ORIGINAL_DIRECTION = DIRECTION_PROFILES["resnet50-cars"]


def _block_profile_training() -> TrainingConfig:
    """Set the CIFAR schedule for block profiles measured during training."""
    return TrainingConfig(
        lr=0.1, batch_size=128, epochs=100,
        optimizer="sgd", momentum=0.9, weight_decay=5e-4, scheduler="cosine",
    )


@dataclass
class Exp8Config:
    """Measure Hessian mass and coupling at selected weight snapshots."""

    archs: list[str] = field(default_factory=lambda: ["resnet18", "plain_resnet18"])
    dataset: str = "cifar100"  # "cifar100" | "cifar10" | "imagenet32" | "stanford_cars"
    num_classes: int = 100
    pretrained: bool = False

    image_size: int = 32

    # Decoding Stanford Cars and ImageNet-32 benefits from parallel workers.
    num_workers: int = 4

    n_probes: int = HessianConfig.n_probes
    hessian_batch_size: int = HessianConfig.hessian_batch_size

    checkpoint_epochs: list[str] = field(
        default_factory=lambda: ["init", "mid", "final"]
    )

    training: TrainingConfig = field(default_factory=_block_profile_training)

    # Exclude the output location from measurement provenance.
    output_dir: str = field(default="results/exp8", metadata={"provenance": False})

    # Save weight snapshots so later measurements can reuse them.
    save_checkpoints: bool = False

    # Retain the restore source in metadata because it determines the weights.
    restore_checkpoints_dir: str | None = None

    # Share the generator seed across probe counts to isolate their effect.
    probe_sweep: list[int] = field(default_factory=list)

    # Measure the top eigenpair once for both rank-one diagnostics.
    with_rank1: bool = False

    # Refining a partition increases exact discarded mass, but noisy estimates may dip.
    granularity: list[str] = field(default_factory=list)

    @classmethod
    def a1_from_scratch(cls) -> Exp8Config:
        """Compare ResNet-18 with its skip-free counterpart on CIFAR-100."""
        return cls._with_fast_training(cls())

    @classmethod
    def a1_width(cls) -> Exp8Config:
        """Vary ResNet width and depth with the same CIFAR-100 protocol."""
        return cls._with_fast_training(
            cls(archs=["resnet18_w0.5", "resnet18", "resnet18_w2.0", "resnet34"])
        )

    @classmethod
    def a1_imagenet32(cls) -> Exp8Config:
        """Compare ResNet-18 and its skip-free counterpart on ImageNet-32."""
        base = cls(dataset="imagenet32", num_classes=1001)
        training = replace(base.training, epochs=30)
        return cls._with_fast_training(replace(base, training=training))

    @staticmethod
    def _with_fast_training(cfg: Exp8Config) -> Exp8Config:
        """Allow non-deterministic kernels during training only."""
        return replace(cfg, training=replace(cfg.training, deterministic=False))

    @classmethod
    def a2_pretrained(cls) -> Exp8Config:
        """Measure pretrained ResNet-50 with a new Stanford Cars head before fine-tuning."""

        training = TrainingConfig(
            lr=0.01, batch_size=64, epochs=0,
            optimizer="sgd", momentum=0.9, weight_decay=1e-4, scheduler="none",
        )

        return cls(
            archs=["resnet50"], dataset="stanford_cars", num_classes=196,
            pretrained=True, image_size=224,

            checkpoint_epochs=["init"], training=training,
        )


HF_DEFAULT_BATCH_SIZE = 4
HF_BATCH_SIZES = {
    "Qwen/Qwen2.5-0.5B": HF_DEFAULT_BATCH_SIZE,
    "meta-llama/Llama-3.2-1B": 2,
}


@dataclass
class Exp9Config:
    """Measure the parameter Hessian of frozen decoder-only transformers."""

    backend: str = "toy"  # "toy" | "hf"
    models: list[str] = field(default_factory=lambda: ["tiny", "small", "base"])
    seq_len: int = 64

    hessian_batch_size: int | None = 8  # None selects the checkpoint-specific budget.
    n_probes: int = 8  # Hutchinson probes per block
    dtype: str = "float32"  # "float32" | "bfloat16"

    attn_granularity: str = "qkv"  # "qkv" (attention visible) | "block" (coarse)

    # None measures all pairs; a band includes nearby pairs and all intra-layer pairs.
    coupling_band: int | None = None

    seeds: list[int] = field(default_factory=lambda: [42, 43, 44])

    @classmethod
    def a3_toy(cls) -> Exp9Config:
        """Measure three sizes of locally initialised toy decoders."""
        return cls()

    @classmethod
    def a3_llm(cls) -> Exp9Config:
        """Measure frozen Qwen and Llama checkpoints in full precision."""
        models = list(HF_BATCH_SIZES)
        return cls(
            backend="hf", models=models, seq_len=128, dtype="float32",

            hessian_batch_size=None, n_probes=8, coupling_band=8, seeds=[42, 43, 44],
        )


def _activation_conditioning_training() -> TrainingConfig:
    """Set training seeds for the exact activation-space measurements."""
    return TrainingConfig(seeds=[42, 43, 44])


def _parameter_conditioning_training() -> TrainingConfig:
    """Set the CIFAR-10 schedule for the matrix-free ResNet measurements."""
    return TrainingConfig(lr=0.1, epochs=100, seeds=[42], weight_decay=5e-4)


@dataclass
class Exp10Config:
    """Measure spectral conditioning in activation and parameter space."""

    parts: list[str] = field(default_factory=lambda: ["mlp", "resnet18"])
    lambdas: list[float] = field(default_factory=lambda: [1e-2, 1e-1])
    n_lanczos_iter: int = 60  # Lanczos steps for both extremes (matrix-free part)
    n_probes: int = HessianConfig.n_probes  # Hutchinson estimate of the squared norm

    neg_tol: float = 1e-8  # negative-eigenvalue threshold, relative to max|lambda|
    hessian_batch_size: int = HessianConfig.hessian_batch_size
    checkpoint_epochs: list[str] = field(default_factory=lambda: ["init", "final"])

    # The activation-space comparison uses a residual scale of depth**(-1/2).
    depth: int = 8
    width: int = 64
    use_layernorm: bool = True
    mlp_training: TrainingConfig = field(default_factory=_activation_conditioning_training)

    resnet_training: TrainingConfig = field(default_factory=_parameter_conditioning_training)


def _single_seed_protocol(base: Exp7Config) -> Exp7Config:
    """Narrow an optimiser comparison preset to one training seed."""
    return replace(base, training=replace(base.training, seeds=[42]))


@dataclass
class Exp11Config:
    """Compare loss changes along a training step with a damped quadratic model."""

    protocol: Exp7Config = field(
        default_factory=lambda: _single_seed_protocol(Exp7Config.b1_cars())
    )

    # Measure before taking each selected step and stop after the last probe.
    probe_steps: list[int] = field(default_factory=lambda: [0, 20, 60, 200, 600, 1500])

    # Compare measured and predicted loss changes at these step fractions.
    t_grid: list[float] = field(
        default_factory=lambda: [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 1.0]
    )

    # Count non-smooth transitions at these step fractions.
    kink_t_grid: list[float] = field(default_factory=lambda: [1e-3, 1e-2, 0.1, 1.0])

    # Require |change - prediction| <= tolerance * |change| throughout the radius.
    tolerance: float = 0.1

    # One Lanczos run estimates both spectral extremes.
    n_lanczos_iter: int = 60
    step_source: str = "kfac"

    @classmethod
    def b1_cars(cls) -> Exp11Config:
        """Measure model validity along the Stanford Cars training trajectory."""
        return cls()

    @classmethod
    def b1_mlp(cls) -> Exp11Config:
        """Measure model validity along a synthetic MLP trajectory."""
        return cls(protocol=_single_seed_protocol(Exp7Config.b1_mlp()))
