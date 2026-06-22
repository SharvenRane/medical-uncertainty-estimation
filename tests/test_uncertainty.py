"""Tests: MC Dropout actually varies, and conformal sets hit their coverage."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
import torch.nn as nn

from mc_dropout import mc_predict, enable_mc_dropout
from conformal import SplitConformalClassifier


def _tiny_model():
    return nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Dropout(0.5),
                         nn.Linear(32, 3))


def test_mc_dropout_produces_spread():
    torch.manual_seed(0)
    model = _tiny_model()
    x = torch.randn(4, 8)
    mean, std, entropy = mc_predict(model, x, passes=40)
    assert mean.shape == (4, 3) and std.shape == (4, 3)
    assert (std > 0).any()          # dropout makes passes differ
    assert (entropy >= 0).all()


def test_plain_eval_has_no_spread():
    model = _tiny_model().eval()    # dropout off -> deterministic
    x = torch.randn(2, 8)
    with torch.no_grad():
        a = torch.softmax(model(x), 1)
        b = torch.softmax(model(x), 1)
    assert torch.allclose(a, b)


def _softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def test_conformal_meets_coverage():
    rng = np.random.default_rng(0)
    n, k = 4000, 5
    labels = rng.integers(0, k, size=n)
    # logits that point at the true label plus noise -> an imperfect classifier
    logits = rng.normal(0, 1, (n, k))
    logits[np.arange(n), labels] += 1.5
    probs = _softmax(logits)

    cal, test = slice(0, 2000), slice(2000, n)
    cc = SplitConformalClassifier(alpha=0.1).calibrate(probs[cal], labels[cal])
    cov = cc.coverage(probs[test], labels[test])
    assert cov >= 0.88              # guarantee is ~0.90, allow finite-sample slack


if __name__ == "__main__":
    test_mc_dropout_produces_spread()
    test_plain_eval_has_no_spread()
    test_conformal_meets_coverage()
    print("all tests passed")
