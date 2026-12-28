"""Models exposing activation boundaries or parameter partitions for curvature."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from torchvision.models.resnet import BasicBlock, ResNet

from .utils import downloads_allowed

_ACTIVATION_MAP = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "softplus": nn.Softplus,

    "leaky_relu": nn.LeakyReLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
}


class _MLPBlock(nn.Module):
    """Linear map with optional normalisation before activation."""

    def __init__(
        self, in_features: int, out_features: int, activation: nn.Module,
        use_layernorm: bool = True, use_spectral_norm: bool = False,
    ) -> None:
        """Build the affine, normalisation and activation operations."""

        super().__init__()
        linear: nn.Module = nn.Linear(in_features, out_features)
        if use_spectral_norm:
            linear = nn.utils.parametrizations.spectral_norm(linear)

        self.linear = linear
        self.ln = nn.LayerNorm(out_features) if use_layernorm else nn.Identity()
        self.act = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform and activate a batch of hidden features."""
        return self.act(self.ln(self.linear(x)))


def _mlp_segments(
    projection: nn.Module, blocks: nn.ModuleList, head: nn.Module, depth: int
) -> list[Callable[[torch.Tensor], torch.Tensor]]:
    """Combine the input projection with the first measurement block."""
    first_block = blocks[0]

    def first(
        x: torch.Tensor, p: nn.Module = projection, b: nn.Module = first_block
    ) -> torch.Tensor:
        """Flatten, project and run the first block."""
        return b(p(x.flatten(1)))

    return [first, *(blocks[i] for i in range(1, depth)), head]


class _StackedMLP(nn.Module):
    """Share the classifier pass and measurement boundaries across MLP architectures."""

    projection: nn.Module
    blocks: nn.ModuleList
    head: nn.Linear
    _depth: int

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Flatten the inputs and apply the sequential classifier."""
        x = self.projection(x.flatten(1))
        for block in self.blocks:
            x = block(x)
        return self.head(x)

    def get_layer_names(self) -> list[str]:
        """Name the intermediate outputs of the hidden blocks."""
        return [f"block_{i}" for i in range(self._depth)]

    def get_segments(self) -> list[Callable[[torch.Tensor], torch.Tensor]]:
        """Return the stages from flattened input to classifier logits."""
        return _mlp_segments(self.projection, self.blocks, self.head, self._depth)


class PlainMLP(_StackedMLP):
    """Feed-forward MLP with a fixed-width projection and sequential layers."""

    def __init__(
        self, input_dim: int = 3072, width: int = 64, depth: int = 8,
        num_classes: int = 10, activation: str = "relu",
        use_layernorm: bool = True, use_spectral_norm: bool = False,
    ) -> None:
        """Build the input projection, fixed-width blocks and classifier."""

        super().__init__()
        act_fn = _ACTIVATION_MAP[activation]

        def make_block(in_features: int) -> _MLPBlock:
            """Construct an independently initialised block with the shared options."""
            return _MLPBlock(
                in_features, width, act_fn(),
                use_layernorm=use_layernorm, use_spectral_norm=use_spectral_norm,
            )

        self.projection = make_block(input_dim)
        self.blocks = nn.ModuleList(make_block(width) for _ in range(depth))
        self.head = nn.Linear(width, num_classes)
        self._depth = depth


class _ResidualMLPBlock(nn.Module):
    """Scaled non-linear residual update with an identity skip."""

    def __init__(
        self, in_features: int, out_features: int,
        activation: nn.Module, alpha: float = 1.0,
    ) -> None:
        """Build the residual transform and store its scaling factor."""

        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.act = activation
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the scaled non-linear transform to the unchanged input."""
        return self.alpha * self.act(self.linear(x)) + x


class ResidualMLP(_StackedMLP):
    """Fixed-width MLP with identity skips and depth-scaled residual branches."""

    def __init__(
        self, input_dim: int = 3072, width: int = 64, depth: int = 8,
        num_classes: int = 10, activation: str = "relu",
    ) -> None:
        """Build fixed-width blocks scaled by the inverse square root of depth."""

        super().__init__()
        act_fn = _ACTIVATION_MAP[activation]

        self.projection = _MLPBlock(input_dim, width, act_fn())
        layers: list[nn.Module] = []
        alpha = 1.0 / depth**0.5
        for _ in range(depth):
            layers.append(_ResidualMLPBlock(width, width, act_fn(), alpha=alpha))

        self.blocks = nn.ModuleList(layers)
        self.head = nn.Linear(width, num_classes)
        self._depth = depth


class BottleneckMLP(_StackedMLP):
    """Sequential MLP with one narrow activation boundary."""

    def __init__(
        self, input_dim: int = 3072, base_width: int = 256,
        bottleneck_width: int = 64, bottleneck_position: int = -1,
        depth: int = 8, num_classes: int = 10, activation: str = "relu",
    ) -> None:
        """Choose the bottleneck position and construct the resulting widths."""

        super().__init__()
        act_fn = _ACTIVATION_MAP[activation]

        if bottleneck_position < 0:
            bottleneck_position = depth // 2
        self._bottleneck_position = bottleneck_position

        out_dims = [base_width] * depth
        out_dims[bottleneck_position] = bottleneck_width

        in_dims = [base_width] + out_dims[:-1]

        self.projection = _MLPBlock(input_dim, base_width, act_fn())
        layers: list[nn.Module] = []
        for i in range(depth):
            layers.append(_MLPBlock(in_dims[i], out_dims[i], act_fn()))
        self.blocks = nn.ModuleList(layers)

        self.head = nn.Linear(out_dims[-1], num_classes)
        self._depth = depth

    @property
    def bottleneck_position(self) -> int:
        """Return the index of the narrow block."""
        return self._bottleneck_position


class DiamondMLP(nn.Module):
    """Two-branch MLP with either a scaled sum or a non-linear merge.

    Concatenation followed by a non-linear merge can introduce mixed activation
    curvature between the branches. A scaled sum leaves the merge itself linear.
    """

    def __init__(
        self, input_dim: int = 3072, width: int = 32, branch_depth: int = 2,
        num_classes: int = 10, activation: str = "relu", merge: str = "sum",
    ) -> None:
        """Build the common stem, two branches, merge and classifier."""

        super().__init__()
        act_fn = _ACTIVATION_MAP[activation]

        self.stem = _MLPBlock(input_dim, width, act_fn())

        self.branch_a = nn.ModuleList(
            [_MLPBlock(width, width, act_fn()) for _ in range(branch_depth)]
        )

        self.branch_b = nn.ModuleList(
            [_MLPBlock(width, width, act_fn()) for _ in range(branch_depth)]
        )

        self._merge_type = merge
        if merge == "cat":
            self.merge_layer = nn.Sequential(nn.Linear(2 * width, width), act_fn())
        else:
            self._inv_sqrt2 = 1.0 / math.sqrt(2.0)

        self.head = nn.Linear(width, num_classes)
        self._branch_depth = branch_depth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify inputs after processing both branches and joining them."""
        h = self.stem(x.flatten(1))
        h_a, h_b = h, h
        for block in self.branch_a:
            h_a = block(h_a)

        for block in self.branch_b:
            h_b = block(h_b)
        h = self._merge(h_a, h_b)
        return self.head(h)

    def forward_with_intermediates(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return logits and activations at the named branch and merge nodes."""
        intermediates: dict[str, torch.Tensor] = {}

        h = self.stem(x.flatten(1))
        h_a, h_b = h, h
        for i, block in enumerate(self.branch_a):
            h_a = block(h_a)
            intermediates[f"A_{i}"] = h_a

        for i, block in enumerate(self.branch_b):
            h_b = block(h_b)
            intermediates[f"B_{i}"] = h_b

        h = self._merge(h_a, h_b)
        intermediates["merge"] = h
        logits = self.head(h)
        return logits, intermediates

    def get_node_names(self) -> list[str]:
        """Names of intermediate DAG nodes (for Hessian pairs)."""
        names: list[str] = []
        for i in range(self._branch_depth):
            names.append(f"A_{i}")

        for i in range(self._branch_depth):
            names.append(f"B_{i}")
        names.append("merge")
        return names

    def _merge(self, h_a: torch.Tensor, h_b: torch.Tensor) -> torch.Tensor:
        """Join the branch activations with the selected merge."""
        if self._merge_type == "cat":
            return self.merge_layer(torch.cat([h_a, h_b], dim=-1))
        return (h_a + h_b) * self._inv_sqrt2


def _disable_shortcuts(base: nn.Module) -> None:
    """Remove identity and projection skips from every residual block."""

    def _make_plain_forward(
        block: BasicBlock,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Bind the main path to the specific residual block."""

        def forward(x: torch.Tensor) -> torch.Tensor:
            """Run the main path with its original convolution strides."""
            out = block.conv1(x)
            out = block.bn1(out)
            out = block.relu(out)
            out = block.conv2(out)

            out = block.bn2(out)
            out = block.relu(out)
            return out

        return forward

    for module in base.modules():
        if isinstance(module, BasicBlock):
            module.forward = _make_plain_forward(module)
            module.downsample = None


class _WideResNet(ResNet):
    """ResNet with scaled stem and stage widths but unchanged residual blocks.

    Scale the stage channels while keeping ``base_width`` at 64, as required
    by the stock BasicBlock.
    """

    def __init__(self, layers: list[int], num_classes: int, width_mult: float) -> None:
        """Construct and initialise the scaled stem and four residual stages."""
        nn.Module.__init__(self)
        self._norm_layer = nn.BatchNorm2d
        self.groups = 1
        self.base_width = 64

        self.dilation = 1
        widths = [round(width * width_mult) for width in (64, 128, 256, 512)]
        self.inplanes = widths[0]

        self.conv1 = nn.Conv2d(
            3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = self._norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(BasicBlock, widths[0], layers[0])
        self.layer2 = self._make_layer(BasicBlock, widths[1], layers[1], stride=2)
        self.layer3 = self._make_layer(BasicBlock, widths[2], layers[2], stride=2)
        self.layer4 = self._make_layer(BasicBlock, widths[3], layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(widths[3] * BasicBlock.expansion, num_classes)
        self._initialise_weights()

    def _initialise_weights(self) -> None:
        """Apply the ResNet initialisation to the width-scaled modules."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


def _imagenet_backbone(
    builder: Callable[..., ResNet], weights: tv_models.WeightsEnum, num_classes: int
) -> ResNet:
    """Use a warm cache by default; only the classifier is initialised afresh."""

    filename = Path(urlparse(weights.url).path).name
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / filename

    if not checkpoint.is_file() and not downloads_allowed():
        raise FileNotFoundError(
            f"Pretrained weights are not cached at {checkpoint}. Populate the Torch cache "
            "or explicitly enable --allow-downloads (OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS=1)."
        )

    base = builder(weights=weights)
    base.fc = nn.Linear(base.fc.in_features, num_classes)
    return base


_RESNET_STAGES = ("layer1", "layer2", "layer3", "layer4")


class SegmentedResNet18(nn.Module):
    """ResNet-18 with activation boundaries at the stem and four stages."""

    def __init__(
        self, num_classes: int = 10, activation: str = "relu",
        *, pretrained: bool = False,
    ) -> None:
        """Build the backbone and optionally replace its ReLU activations."""

        super().__init__()
        self._pretrained = pretrained
        self._base = self._make_base(num_classes)
        self._activation = activation

        if activation != "relu":
            self._replace_activations(activation)

    def _make_base(self, num_classes: int) -> ResNet:
        """Build the wrapped torchvision backbone (overridden for other depths)."""
        if self._pretrained:
            return _imagenet_backbone(
                tv_models.resnet18, tv_models.ResNet18_Weights.IMAGENET1K_V1, num_classes
            )

        return tv_models.resnet18(num_classes=num_classes)

    def _replace_activations(self, activation: str) -> None:
        """Replace the stem activation and the shared activation in each residual block."""
        act_cls = _ACTIVATION_MAP[activation]
        self._base.relu = act_cls()

        for stage in _RESNET_STAGES:
            for block in getattr(self._base, stage):
                block.relu = act_cls()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return classification logits from the wrapped backbone."""
        return self._base(x)

    def get_layer_names(self) -> list[str]:
        """Return the activation boundary names in execution order."""
        return ["stem", *_RESNET_STAGES]

    def get_segments(self) -> list[Callable[[torch.Tensor], torch.Tensor]]:
        """Return the stem, four stages and classifier as separate callables."""
        b = self._base

        def stem(x: torch.Tensor) -> torch.Tensor:
            """Run the initial convolution, normalisation, activation and pool."""
            return b.maxpool(b.relu(b.bn1(b.conv1(x))))

        def head(x: torch.Tensor) -> torch.Tensor:
            """Pool and classify the last stage's feature map."""
            return b.fc(torch.flatten(b.avgpool(x), 1))

        return [stem, *(getattr(b, stage) for stage in _RESNET_STAGES), head]

    def get_param_groups(self) -> dict[str, list[nn.Parameter]]:
        """Group the stem, stages and head in execution order.

        Normalisation parameters belong to the segment that uses them.
        """
        b = self._base
        groups = {"stem": list(b.conv1.parameters()) + list(b.bn1.parameters())}
        for stage in _RESNET_STAGES:
            groups[stage] = list(getattr(b, stage).parameters())

        groups["head"] = list(b.fc.parameters())
        return groups


class SegmentedPlainResNet18(SegmentedResNet18):
    """Plain ResNet-18 retaining the main path and its strides in each block."""

    def __init__(self, num_classes: int = 10, activation: str = "relu") -> None:
        """Construct the backbone and remove each residual shortcut."""
        super().__init__(num_classes=num_classes, activation=activation)
        _disable_shortcuts(self._base)


class SegmentedResNet50(SegmentedResNet18):
    """ResNet-50 with the same stage partition and an optional pretrained trunk."""

    def __init__(
        self, num_classes: int = 196,
        *, pretrained: bool = True, activation: str = "relu",
    ) -> None:
        """Build the backbone with a fresh classifier of the requested size."""

        super().__init__(
            num_classes=num_classes, activation=activation, pretrained=pretrained
        )

    def _make_base(self, num_classes: int) -> ResNet:
        """Use ImageNet weights when requested and initialise the new classifier."""
        if self._pretrained:
            return _imagenet_backbone(
                tv_models.resnet50, tv_models.ResNet50_Weights.IMAGENET1K_V2, num_classes
            )

        return tv_models.resnet50(num_classes=num_classes)


class SegmentedResNet34(SegmentedResNet18):
    """ResNet-34 with the same stage partition as ResNet-18."""

    def _make_base(self, num_classes: int) -> ResNet:
        """Construct a ResNet-34 with the target number of classes."""
        return tv_models.resnet34(num_classes=num_classes)


class SegmentedWideResNet18(SegmentedResNet18):
    """ResNet-18 with width-scaled channels and unchanged stage boundaries."""

    def __init__(
        self, num_classes: int = 10, *, width_mult: float = 1.0, activation: str = "relu"
    ) -> None:
        """Set the width multiplier before building the backbone."""
        self._width_mult = width_mult
        super().__init__(num_classes=num_classes, activation=activation)

    def _make_base(self, num_classes: int) -> ResNet:
        """Scale the channels while retaining the two blocks in each stage."""
        return _WideResNet([2, 2, 2, 2], num_classes, self._width_mult)


class SegmentedMLP(nn.Module):
    """Fully connected classifier with one parameter group per linear layer."""

    def __init__(
        self, *, in_dim: int = 64, hidden: int = 64,
        depth: int = 3, num_classes: int = 10,
    ) -> None:
        """Build the hidden linear layers and classification head."""

        super().__init__()
        widths = [in_dim] + [hidden] * depth

        self.blocks = nn.ModuleList(
            nn.Linear(widths[i], widths[i + 1]) for i in range(depth)
        )

        self.head = nn.Linear(hidden, num_classes)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the hidden ReLU layers and return the logits."""
        h = x.flatten(1)
        for block in self.blocks:
            h = self.act(block(h))
        return self.head(h)

    def get_param_groups(self) -> dict[str, list[nn.Parameter]]:
        """Return linear-layer groups in execution order."""
        groups: dict[str, list[nn.Parameter]] = {
            f"fc{i}": list(block.parameters()) for i, block in enumerate(self.blocks)
        }
        groups["head"] = list(self.head.parameters())

        return groups


class ToyAttentionModel(nn.Module):
    """Single-head self-attention exposing query, key, value and output nodes."""

    def __init__(self, d_model: int = 16, seq_len: int = 8) -> None:
        """Build the three attention projections and scalar regression head."""
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.scale = 1.0 / math.sqrt(d_model)

        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)

        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Regress on the mean of the attention outputs over query positions."""
        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)
        attn_out = self._attend(Q, K, V)

        return self.head(attn_out.mean(dim=1))

    def forward_with_intermediates(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the regression output and the four named attention activations."""
        intermediates: dict[str, torch.Tensor] = {}

        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)

        intermediates["Q"] = Q
        intermediates["K"] = K
        intermediates["V"] = V

        attn_out = self._attend(Q, K, V)
        intermediates["attn_out"] = attn_out

        pooled = attn_out.mean(dim=1)
        output = self.head(pooled)
        return output, intermediates

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Use scaled query-key scores to weight the value vectors."""
        scores = torch.bmm(q, k.transpose(1, 2)) * self.scale
        weights = F.softmax(scores, dim=-1)
        return torch.bmm(weights, v)

    def get_node_names(self) -> list[str]:
        """Names of intermediate nodes for Hessian pair computation."""
        return ["Q", "K", "V", "attn_out"]


class ToyReluMLP(nn.Module):
    """Per-position ReLU control with zero activation second derivative almost everywhere."""

    def __init__(self, d_model: int = 16, seq_len: int = 8) -> None:
        """Build three shared per-position transforms and a regression head."""
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len

        self.layer1 = nn.Linear(d_model, d_model)
        self.layer2 = nn.Linear(d_model, d_model)
        self.layer3 = nn.Linear(d_model, d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict one scalar per example by pooling over positions."""
        h = F.relu(self.layer1(x))
        h = F.relu(self.layer2(h))
        h = F.relu(self.layer3(h))
        return self.head(h.mean(dim=1))

    def forward_with_intermediates(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the prediction and the first two hidden activations."""
        intermediates: dict[str, torch.Tensor] = {}

        f0 = F.relu(self.layer1(x))
        f1 = F.relu(self.layer2(f0))
        f2 = F.relu(self.layer3(f1))

        intermediates["block_0"] = f0
        intermediates["block_1"] = f1

        output = self.head(f2.mean(dim=1))
        return output, intermediates
