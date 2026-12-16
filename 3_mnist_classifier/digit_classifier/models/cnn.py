import numpy as np
import torch
import torch.nn as nn

from digit_classifier.interface import DigitClassificationInterface


class CNNClassifier(DigitClassificationInterface):
    """PyTorch CNN. Input: 28x28x1 tensor. Pass a trained `model` or get random weights."""

    def __init__(self, model: nn.Module | None = None):
        if model is None:
            model = nn.Sequential(
                nn.Conv2d(1, 8, 3), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(8, 16, 3), nn.ReLU(), nn.MaxPool2d(2),
                nn.Flatten(), nn.Linear(16 * 5 * 5, 10),
            )
        self.model = model.eval()

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """Convert a (28, 28, 1) array to a (1, 1, 28, 28) float tensor."""
        return torch.from_numpy(image).float().permute(2, 0, 1).unsqueeze(0)

    def predict(self, image: np.ndarray) -> int:
        with torch.inference_mode():
            return int(self.model(self.preprocess(image)).argmax(dim=1).item())
