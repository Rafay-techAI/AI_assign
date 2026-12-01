# Task C2 Dataset: XSum (Extreme Summarisation)

- **Source:** Hugging Face (`EdinburghNLP/xsum`)
- **URL:** https://huggingface.co/datasets/EdinburghNLP/xsum
- **Shape:** 226,711 BBC news articles (204k train / 11k val / 11k test); notebook samples 20k / 1k / 1k.

## How to load
```python
from datasets import load_dataset
xsum = load_dataset("EdinburghNLP/xsum")
```
