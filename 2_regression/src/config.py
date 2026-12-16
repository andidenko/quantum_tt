"""Project-wide paths and constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "hidden_test.csv"

RESULTS_DIR = ROOT / "results"
EXPERIMENTS_PATH = RESULTS_DIR / "experiments.csv"
OOF_DIR = RESULTS_DIR / "oof"
PREDICTIONS_PATH = RESULTS_DIR / "predictions.csv"

MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"

TARGET = "target"
SEED = 42
N_FOLDS = 5
