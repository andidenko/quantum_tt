import numpy as np
import pytest

from digit_classifier import DigitClassificationInterface, DigitClassifier, register
from digit_classifier.models.random import RandomClassifier

ALGORITHMS = ["cnn", "rf", "rand"]


class Spy(DigitClassificationInterface):
    def __init__(self):
        self.calls = []

    def predict(self, image):
        self.calls.append(image)
        return 5


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_predict_returns_int_in_range(algorithm, image):
    pred = DigitClassifier(algorithm).predict(image)
    assert type(pred) is int and 0 <= pred <= 9


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_predict_accepts_uint8(algorithm):
    image = np.random.default_rng(0).integers(0, 256, (28, 28, 1), dtype=np.uint8)
    assert 0 <= DigitClassifier(algorithm).predict(image) <= 9


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_predict_does_not_modify_input(algorithm, image):
    copy = image.copy()
    DigitClassifier(algorithm).predict(image)
    assert np.array_equal(image, copy)


def test_unknown_algorithm():
    with pytest.raises(ValueError, match="cnn"):
        DigitClassifier("svm")


@pytest.mark.parametrize("shape", [(28, 28), (1, 28, 28), (28, 28, 3), (10, 10, 1), (784,), (1, 28, 28, 1)])
def test_invalid_shape(shape):
    with pytest.raises(ValueError, match="shape"):
        DigitClassifier("rand").predict(np.zeros(shape))


def test_invalid_shape_does_not_reach_model():
    register("spy", Spy)
    classifier = DigitClassifier("spy")
    with pytest.raises(ValueError):
        classifier.predict(np.zeros((28, 28)))
    assert classifier.model.calls == []


def test_predict_delegates_to_model(image):
    register("spy", Spy)
    classifier = DigitClassifier("spy")
    assert classifier.predict(image) == 5
    assert classifier.model.calls[0] is image


def test_kwargs_passed_to_model(image):
    a, b = DigitClassifier("rand", seed=42), DigitClassifier("rand", seed=42)
    assert isinstance(a.model, RandomClassifier)
    assert [a.predict(image) for _ in range(10)] == [b.predict(image) for _ in range(10)]


def test_train_not_implemented():
    with pytest.raises(NotImplementedError):
        DigitClassifier("rand").train()
