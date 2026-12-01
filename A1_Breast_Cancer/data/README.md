# Task A1 Dataset: Breast Cancer Wisconsin (Diagnostic)

- **Source:** UCI Machine Learning Repository (ID 17) / scikit-learn built-in dataset
- **URL:** https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- **Shape:** 569 samples x 30 numeric features; binary target (`malignant`, `benign`)

## How to download / load
The notebook loads the dataset directly via `sklearn.datasets.load_breast_cancer()`, or from UCI:
```python
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer(as_frame=True)
```
Or via `ucimlrepo`:
```python
from ucimlrepo import fetch_ucirepo
dataset = fetch_ucirepo(id=17)
```
