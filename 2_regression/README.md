# 2. Regression on tabular data

Predict `target` from 53 anonymized features (`train.csv`, 90k rows). Metric: RMSE.

## Result
During EDA (`notebooks/01_eda.ipynb`) I found that `target = (feature 6)² + feature 7`. The other 51 features carry are redundant and carry no signal.
A linear regression on `[f6², f7]` recovers coefficients 1, 1 and intercept 0. 5-fold CV RMSE ≈ 1e-13 (float precision).

## Setup
```
pip install -r ../requirements.txt
```
Put `train.csv` and `hidden_test.csv` in `data/`.

## Usage
```
python scripts/train.py      # CV + fit, saves models/model.joblib
python scripts/predict.py    # writes results/predictions.csv
```

## Structure
```
notebooks/01_eda.ipynb   exploratory data analysis
src/config.py            paths and constants
src/preprocessing.py     data loading, column checks
src/features.py          feature engineering shared by train and predict
scripts/train.py         training
scripts/predict.py       inference
results/predictions.csv  predictions for hidden_test.csv
```
