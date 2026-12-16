import numpy as np

from digit_classifier import DigitClassifier

image = np.random.default_rng(0).random((28, 28, 1), dtype=np.float32)
for algorithm in ("cnn", "rf", "rand"):
    print(algorithm, DigitClassifier(algorithm).predict(image))
