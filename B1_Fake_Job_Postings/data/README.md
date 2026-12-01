# Task B1 Dataset: Real or Fake Job Postings (EMSCAD)

- **Source:** Kaggle (`shivamb/real-or-fake-fake-jobposting-prediction`)
- **URL:** https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
- **Shape:** 17,880 postings x 17 inputs; binary target (`fraudulent`)

## How to download
Requires a Kaggle API token (`~/.kaggle/kaggle.json`):
```bash
kaggle datasets download -d shivamb/real-or-fake-fake-jobposting-prediction --unzip -p data/
```
Place `fake_job_postings.csv` inside `B1_Fake_Job_Postings/data/`.
