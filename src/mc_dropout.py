"""Monte Carlo Dropout: keep dropout on at inference and run several passes to
get a predictive distribution instead of a single point estimate.

The spread across passes is the model's epistemic uncertainty, which is exactly
what you want to flag for human review in a clinical setting.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def enable_mc_dropout(model: nn.Module) -> None:
    """Put the model in eval mode but turn dropout layers back on."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()


@torch.no_grad()
def mc_predict(model: nn.Module, x: torch.Tensor, passes: int = 30):
    """Run `passes` stochastic forward passes.

    Returns mean probabilities, the per-class standard deviation across passes,
    and the predictive entropy (a single uncertainty score per sample).
    """
    enable_mc_dropout(model)
    probs = torch.stack([torch.softmax(model(x), dim=1) for _ in range(passes)])
    mean = probs.mean(0)
    std = probs.std(0)
    entropy = -(mean * torch.log(mean.clamp_min(1e-12))).sum(1)
    return mean, std, entropy
