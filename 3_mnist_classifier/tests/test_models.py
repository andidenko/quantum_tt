import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier

from digit_classifier.models.cnn import CNNClassifier
from digit_classifier.models.random import RandomClassifier
from digit_classifier.models.random_forest import RFClassifier


class FixedLogits(nn.Module):
    def __init__(self, digit: int):
        super().__init__()
        self.digit = digit

    def forward(self, x):
        assert x.shape == (1, 1, 28, 28)
        return nn.functional.one_hot(torch.tensor([self.digit]), 10).float()


def test_cnn_preprocess_shape_and_dtype(image):
    tensor = CNNClassifier().preprocess(image)
    assert tuple(tensor.shape) == (1, 1, 28, 28)
    assert tensor.dtype == torch.float32


def test_cnn_preprocess_keeps_pixel_layout(image):
    tensor = CNNClassifier().preprocess(image)
    assert np.allclose(tensor[0, 0].numpy(), image[:, :, 0])


def test_cnn_uses_injected_model(image):
    assert CNNClassifier(FixedLogits(4)).predict(image) == 4


def test_cnn_sets_eval_mode():
    model = FixedLogits(0).train()
    CNNClassifier(model)
    assert not model.training


def test_cnn_is_deterministic(image):
    cnn = CNNClassifier()
    assert cnn.predict(image) == cnn.predict(image)


def test_rf_preprocess_flattens_row_major(image):
    features = RFClassifier().preprocess(image)
    assert features.shape == (1, 784)
    assert np.array_equal(features[0], image.flatten())


def test_rf_uses_injected_model(image):
    model = RandomForestClassifier(n_estimators=1).fit(np.zeros((2, 784)), [3, 3])
    pred = RFClassifier(model).predict(image)
    assert pred == 3 and type(pred) is int


def test_random_preprocess_is_center_crop(image):
    crop = RandomClassifier().preprocess(image)
    assert crop.shape == (10, 10)
    assert np.array_equal(crop, image[9:19, 9:19, 0])


def test_random_seed_is_reproducible(image):
    a, b = RandomClassifier(seed=1), RandomClassifier(seed=1)
    assert [a.predict(image) for _ in range(20)] == [b.predict(image) for _ in range(20)]


def test_random_covers_all_digits(image):
    model = RandomClassifier(seed=0)
    assert {model.predict(image) for _ in range(500)} == set(range(10))
