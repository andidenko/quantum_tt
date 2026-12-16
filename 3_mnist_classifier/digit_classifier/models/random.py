import numpy as np

from digit_classifier.interface import DigitClassificationInterface


class RandomClassifier(DigitClassificationInterface):
    """Returns a random digit. Input: 10x10 center crop."""

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Take the 10x10 center crop."""
        return image[9:19, 9:19, 0]

    def predict(self, image: np.ndarray) -> int:
        self.preprocess(image)
        return int(self.rng.integers(10))
