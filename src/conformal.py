"""Split conformal prediction for classification.

Turns any classifier's softmax scores into prediction sets that come with a
coverage guarantee: at confidence 1 - alpha, the true label sits inside the set
at least that often, with no assumption about the model being calibrated.
"""
from __future__ import annotations

import numpy as np


class SplitConformalClassifier:
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.qhat: float | None = None

    def calibrate(self, cal_probs: np.ndarray, cal_labels: np.ndarray) -> "SplitConformalClassifier":
        """cal_probs: (n, classes) softmax. Nonconformity is 1 - prob of true class."""
        n = len(cal_labels)
        scores = 1.0 - cal_probs[np.arange(n), cal_labels]
        level = np.ceil((n + 1) * (1 - self.alpha)) / n
        self.qhat = float(np.quantile(scores, min(level, 1.0), method="higher"))
        return self

    def predict_set(self, probs: np.ndarray) -> list[np.ndarray]:
        """Return, per sample, the array of labels whose prob is high enough."""
        if self.qhat is None:
            raise RuntimeError("call calibrate() first")
        return [np.where(row >= 1.0 - self.qhat)[0] for row in probs]

    def coverage(self, probs: np.ndarray, labels: np.ndarray) -> float:
        """Empirical fraction of samples whose true label is in the set."""
        sets = self.predict_set(probs)
        return float(np.mean([labels[i] in sets[i] for i in range(len(labels))]))
