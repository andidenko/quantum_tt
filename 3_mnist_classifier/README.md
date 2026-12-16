# 3. MNIST classifier (OOP)

`DigitClassifier(algorithm)` exposes one `predict(image)` for all models: input `(28, 28, 1)` array, output a Python `int` in 0-9.

| algorithm | class | model input |
|---|---|---|
| `cnn` | `CNNClassifier` (PyTorch) | 1x1x28x28 tensor |
| `rf` | `RFClassifier` (scikit-learn) | 784-element array |
| `rand` | `RandomClassifier` (NumPy) | 10x10 center crop |

## Design
- `DigitClassificationInterface` (ABC): the contract new models implement.
- Each model class does its own input preprocessing.
- `MODELS` registry in `classifier.py` maps names to classes. Add a model with `register("name", MyClass)`, with no change to `DigitClassifier`.
- `DigitClassifier.predict` validates the shape; `train` raises `NotImplementedError`.
- Models are not trained. `CNNClassifier(model=...)` and `RFClassifier(model=...)` accept trained models. By default the CNN has random weights and the RF is fitted on dummy data, so the demo runs.

## Run
```
pip install -r requirements.txt
python scripts/example.py
python -m pytest
```
