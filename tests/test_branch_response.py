"""Check that intermediate activations belong to the measured forward pass."""

import pytest
import torch

from off_block_hessian.experiments.models import DiamondMLP


@pytest.mark.parametrize("merge", ["sum", "cat"])
def test_branch_responses_recover_stem_gradient(merge):
    """Independent branch contributions must add up to the total stem gradient."""
    net = DiamondMLP(input_dim=5, width=4, activation="softplus", merge=merge)
    batch = torch.randn(3, 5)

    prediction, states = net.forward_with_intermediates(batch)
    torch.testing.assert_close(prediction, net(batch))

    weight = next(net.stem.parameters())
    left, right = states["A_0"], states["B_0"]
    loss = prediction.square().sum()
    expected = torch.autograd.grad(loss, weight, retain_graph=True)[0]

    grad = torch.autograd.grad(loss, (left, right), retain_graph=True)
    direct = torch.autograd.grad((left, right), weight, grad_outputs=grad)[0]
    torch.testing.assert_close(direct, expected)
