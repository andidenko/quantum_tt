import numpy as np
import pytest

from src.classifier import MODELS


@pytest.fixture
def image():
    return np.random.default_rng(0).random((28, 28, 1), dtype=np.float32)


@pytest.fixture(autouse=True)
def restore_registry():
    saved = dict(MODELS)
    yield
    MODELS.clear()
    MODELS.update(saved)
