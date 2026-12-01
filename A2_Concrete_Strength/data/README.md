# Task A2 Dataset: Concrete Compressive Strength

- **Source:** UCI Machine Learning Repository (ID 165)
- **URL:** https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength
- **Shape:** 1,030 samples x 8 numeric inputs; continuous target (compressive strength in MPa)

## How to download / load
Via `ucimlrepo`:
```python
from ucimlrepo import fetch_ucirepo
concrete = fetch_ucirepo(id=165)
X = concrete.data.features
y = concrete.data.targets
```
