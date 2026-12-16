from abc import ABC, abstractmethod

import numpy as np


class DigitClassificationInterface(ABC):
    """Contract for digit classifiers. Implement `predict` and register the class to add a model."""

    @abstractmethod
    def predict(self, image: np.ndarray) -> int:
        """Take a 28x28x1 image, return a digit 0-9."""
