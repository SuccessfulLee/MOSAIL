# MOSAIL

MOSAIL is a semi-supervised online classifier for data streams affected
by concept drift. It combines a random-feature global classifier with
prototype-local experts and a recent-label k-nearest-neighbor expert.
Multi-scale drift statistics guide prototype adaptation, and two
screening paths share a class-level budget for pseudo-label updates.

## Files

| File | Purpose |
| --- | --- |
| `MOSAIL.py` | Standalone model and online learning interface |
| `run_demo.py` | Reproducible demonstration on a synthetic stream with one abrupt change |
| `requirements.txt` | Python dependency |

## Quick start

Run the following commands from the directory containing the files.

```sh
python -m pip install -r requirements.txt
python run_demo.py
```

Verified with Python 3.12.4 and NumPy 2.5.4.

The demo processes 2,048 samples by default and reveals 5% of the labels.
It reports accuracy over the whole stream and on either side of the
change, along with the number of revealed labels and the cumulative
pseudo-label update weight for each class.

```sh
python run_demo.py --samples 4096 --label-rate 0.10 --seed 1009
```

## Use on your own stream

Initialize the model with the input dimension and number of classes.
Encode class labels as integers from `0` to `n_classes - 1` and use
`None` when a label is unavailable. Each call to `step` returns a
prediction made before learning from that arrival.

```python
from MOSAIL import MOSAIL

model = MOSAIL(n_features=2, n_classes=2)
stream = [([0.2, -0.1], 0), ([0.8, 0.4], None), ([1.2, 0.7], 1)]

for x, y in stream:
    result = model.step(x, y)
    print(result.prediction, result.probabilities)

model.flush()
```

Call `flush()` at the end of the stream to process any partial block.
Use `predict_proba(x)` for a prediction with learning disabled. The
default model uses 128 random Fourier features and blocks of 32 samples.
