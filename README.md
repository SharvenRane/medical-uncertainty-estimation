# Medical Uncertainty Estimation

A single prediction is not enough when a miss has real consequences. This gives
a model two honest ways to say how sure it is, so the uncertain cases can be sent
to a person instead of being trusted blindly.

Monte Carlo Dropout keeps dropout switched on at inference and runs the image
through several times. If the answers jump around, the model is unsure, and the
spread across those passes is the uncertainty score. Conformal prediction takes a
different route: it calibrates on a held out set and returns a set of labels
rather than one, with a real coverage guarantee, so at 90 percent confidence the
true label lands in the set at least 90 percent of the time, whether or not the
model was well calibrated to begin with.

## Using it

```python
from mc_dropout import mc_predict
mean, std, entropy = mc_predict(model, x, passes=30)   # entropy flags the unsure ones

from conformal import SplitConformalClassifier
cc = SplitConformalClassifier(alpha=0.1).calibrate(cal_probs, cal_labels)
sets = cc.predict_set(test_probs)                      # a label set per sample
```

## Tests

```
pip install -r requirements.txt
pytest tests/ -q
```

The tests confirm dropout actually makes the passes differ while plain eval mode
stays deterministic, and that the conformal sets really do hit their coverage
target on a held out split.
