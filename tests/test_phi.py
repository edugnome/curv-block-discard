"""Parameter partitions and pair selection in minibatch Phi estimates."""

import math
from itertools import combinations

import torch
import torch.nn as nn
from torch import Tensor

from off_block_hessian.experiments import phi


class _LinearChain(nn.Module):
    """Three blocks whose parameter order differs from both name and size order."""

    def __init__(self) -> None:
        """Use different widths and bias settings to distinguish the groups."""
        super().__init__()
        self.input = nn.Linear(4, 3, bias=False)
        self.middle = nn.Linear(3, 4)
        self.head = nn.Linear(4, 2)

    def forward(self, x: Tensor) -> Tensor:
        """Compose the three projections."""
        return self.head(self.middle(self.input(x)))

    def get_param_groups(self) -> dict[str, list[nn.Parameter]]:
        """Keep the weight and bias of each projection together."""
        return {name: list(layer.parameters()) for name, layer in self.named_children()}


def _batch() -> tuple[_LinearChain, Tensor, Tensor]:
    """Draw a reproducible regression problem with non-zero block interactions."""
    torch.manual_seed(0)
    return _LinearChain().eval(), torch.randn(8, 4), torch.randn(8, 2)


def test_group_sizes_follow_model_order() -> None:
    """Count both weights and biases in the model's original block order."""
    model, x, y = _batch()
    sizes = [sum(p.numel() for p in layer.parameters()) for layer in model.children()]
    assert phi.group_sizes_of(model) == sizes

    report = phi.measure_phi(model, x, y, nn.MSELoss(), n_probes=4)
    assert report["group_sizes"] == sizes
    assert list(report["diag_frob"]) == list(model.get_param_groups())


def test_coupling_subset_retains_all_diagonal_blocks() -> None:
    """Report selected couplings while estimating Phi from the full Hessian and its diagonal blocks."""
    model, x, y = _batch()
    first, _, last = model.get_param_groups()
    pairs = [(first, last)]

    out = phi.measure_phi(model, x, y, nn.MSELoss(), n_probes=8, coupling_pairs=pairs)
    assert list(out["coupling"]) == [f"{first}->{last}"]
    assert list(out["diag_frob"]) == list(model.get_param_groups())
    assert math.isfinite(out["phi"]) and out["phi"] <= 1


def test_unrestricted_coupling_covers_every_pair_once() -> None:
    """The full pair decomposition gives a fraction between zero and one."""
    model, x, y = _batch()
    out = phi.measure_phi(model, x, y, nn.MSELoss(), n_probes=4)
    pairs = combinations(model.get_param_groups(), 2)

    assert set(out["coupling"]) == {f"{v}->{w}" for v, w in pairs}
    assert 0.0 <= out["phi"] <= 1.0


def test_diagonal_profile_uses_full_probes_without_pairs() -> None:
    """With the same probes, omitting pair measurements preserves Phi and the norms."""
    model, x, y = _batch()
    gen = torch.Generator().manual_seed(7)
    args = model, x, y, nn.MSELoss(), 4
    profile = phi.measure_phi_and_diag_frob(*args, generator=gen)

    gen.manual_seed(7)
    ref = phi.measure_phi(*args, generator=gen, coupling_pairs=[])
    assert profile == {"phi": ref["phi"], "diag_frob": ref["diag_frob"]}
    assert list(profile["diag_frob"]) == list(model.get_param_groups())
    assert all(math.isfinite(v) and v >= 0 for v in profile["diag_frob"].values())
