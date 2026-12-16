# Data Science Engineer test task

## Short notes

These tasks were quite easy, but interesting. I think I spend 20% of time on the first task, 50% - on the second task, 20% - on the third, and 10% on polishing the repo.

I solved task with the help of AI assistant (honestly, I wouldn't believe a person who says that they don't use AI for test tasks).

Also, I hope this test task will be reviewed by a real person, not AI. I am ready to explain and defend my solution.

Below is a small guide on how to run solutions and read results.

## How to run

Three independent solutions. Install the shared dependencies once (Python 3.10+), then run each task from its own folder.

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Counting islands: [1_counting_islands](1_counting_islands/README.md)
Counts islands in an M×N grid with five algorithms (DFS, BFS, Union-Find, CCL) and benchmarks them.
```
cd 1_counting_islands
python benchmark.py
pytest
```

### 2. Regression on tabular data: [2_regression](2_regression/README.md)
Predicts `target` from 53 anonymized features. EDA shows `target = f6² + f7`, so a linear model on two features reaches RMSE ≈ 0.
Put `train.csv` and `hidden_test.csv` in `2_regression/data/` first.
```
cd 2_regression
python scripts/train.py
python scripts/predict.py
```

### 3. MNIST classifier (OOP): [3_mnist_classifier](3_mnist_classifier/README.md)
`DigitClassifier(algorithm)` gives one `predict` interface over CNN, Random Forest and random models.
```
cd 3_mnist_classifier
python scripts/example.py
pytest
```
