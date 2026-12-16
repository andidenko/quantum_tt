import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from digit_classifier import DigitClassifier

image = np.random.default_rng(0).random((28, 28, 1), dtype=np.float32)
for algorithm in ("cnn", "rf", "rand"):
    print(algorithm, DigitClassifier(algorithm).predict(image))
