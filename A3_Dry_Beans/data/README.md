# Task A3 Dataset: Dry Bean Dataset

- **Source:** UCI Machine Learning Repository (ID 602)
- **URL:** https://archive.ics.uci.edu/dataset/602/dry+bean+dataset
- **Shape:** 13,611 samples x 16 numeric shape features; 7 bean variety classes

## How to download / load
Via `ucimlrepo`:
```python
from ucimlrepo import fetch_ucirepo
dry_bean = fetch_ucirepo(id=602)
X = dry_bean.data.features
y = dry_bean.data.targets
```
