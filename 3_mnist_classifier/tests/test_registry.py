import pytest

from digit_classifier import DigitClassificationInterface, DigitClassifier, register
from digit_classifier.classifier import MODELS
from digit_classifier.models.cnn import CNNClassifier
from digit_classifier.models.random import RandomClassifier
from digit_classifier.models.random_forest import RFClassifier


class Constant(DigitClassificationInterface):
    def __init__(self, value: int = 7):
        self.value = value

    def predict(self, image):
        return self.value


def test_default_algorithms():
    assert MODELS == {"cnn": CNNClassifier, "rf": RFClassifier, "rand": RandomClassifier}


@pytest.mark.parametrize("algorithm, cls", [("cnn", CNNClassifier), ("rf", RFClassifier), ("rand", RandomClassifier)])
def test_creates_model_by_name(algorithm, cls):
    assert isinstance(DigitClassifier(algorithm).model, cls)


def test_register_custom_model(image):
    register("const", Constant)
    assert DigitClassifier("const").predict(image) == 7


def test_register_custom_model_with_kwargs(image):
    register("const", Constant)
    assert DigitClassifier("const", value=3).predict(image) == 3


def test_register_overrides_existing(image):
    register("rand", Constant)
    assert DigitClassifier("rand").predict(image) == 7


def test_interface_cannot_be_instantiated():
    with pytest.raises(TypeError):
        DigitClassificationInterface()


def test_model_without_predict_cannot_be_created():
    class Broken(DigitClassificationInterface):
        pass

    register("broken", Broken)
    with pytest.raises(TypeError):
        DigitClassifier("broken")
