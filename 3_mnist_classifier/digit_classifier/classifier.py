import numpy as np

from digit_classifier.interface import DigitClassificationInterface
from digit_classifier.models.cnn import CNNClassifier
from digit_classifier.models.random import RandomClassifier
from digit_classifier.models.random_forest import RFClassifier

MODELS: dict[str, type[DigitClassificationInterface]] = {
    "cnn": CNNClassifier,
    "rf": RFClassifier,
    "rand": RandomClassifier,
}


def register(name: str, cls: type[DigitClassificationInterface]) -> None:
    """Make `cls` available as `DigitClassifier(name)`."""
    MODELS[name] = cls


class DigitClassifier:
    """Classifies 28x28x1 digit images with the algorithm chosen by name.

    Args:
        algorithm: registered model name, e.g. "cnn", "rf" or "rand".
        **kwargs: passed to the model constructor.
    """

    def __init__(self, algorithm: str, **kwargs):
        if algorithm not in MODELS:
            raise ValueError(f"Unknown algorithm {algorithm!r}, available: {sorted(MODELS)}")
        self.model = MODELS[algorithm](**kwargs)

    def predict(self, image: np.ndarray) -> int:
        """Return the predicted digit (0-9) for a (28, 28, 1) image.

        Raises:
            ValueError: if the image has a different shape.
        """
        if image.shape != (28, 28, 1):
            raise ValueError(f"Expected image of shape (28, 28, 1), got {image.shape}")
        return self.model.predict(image)

    def train(self, *args, **kwargs):
        """Not supported: pass pre-trained models to the constructor instead."""
        raise NotImplementedError("Training is not supported")
