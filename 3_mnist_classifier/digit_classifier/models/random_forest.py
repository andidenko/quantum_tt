import numpy as np
from sklearn.ensemble import RandomForestClassifier

from digit_classifier.interface import DigitClassificationInterface


class RFClassifier(DigitClassificationInterface):
    """Scikit-learn Random Forest. Input: 1-d array of length 784. Pass a fitted `model`."""

    def __init__(self, model: RandomForestClassifier | None = None):
        if model is None:
            rng = np.random.default_rng(0)
            model = RandomForestClassifier(n_estimators=10, random_state=0)
            model.fit(rng.random((100, 784)), np.arange(100) % 10)
        self.model = model

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Flatten the image into a single 784-feature sample."""
        return image.reshape(1, 784)

    def predict(self, image: np.ndarray) -> int:
        return int(self.model.predict(self.preprocess(image))[0])
