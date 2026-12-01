# AI101 Machine Learning Assignment — Three Data Modalities

| Field | Details |
| :--- | :--- |
| **Student Name** | AbdulRafay |
| **Roll Number** | 70174782 |
| **Section** | A |
| **Course** | Introduction to Artificial Intelligence (AI-101) — Fall 2026 |
| **Instructor** | Dr. Muhammad Awais (AI Architect, Department of Intelligent Systems, The University of Lahore) |
| **Repository** | https://github.com/Rafay-techAI/AI_assign |

---

## Attempted Tasks (All 9 Tasks — 3 Primary Graded + 6 Bonus)

### Primary Graded Tasks (1 per Pool)
- **Pool A (Numerical):** [`A1` — Breast Cancer Diagnosis](A1_Breast_Cancer/A1_notebook.ipynb) | [Report PDF](A1_Breast_Cancer/report/70174782_A1_Report.pdf)
- **Pool B (Mixed Numerical + Text):** [`B1` — Fraudulent Job Postings](B1_Fake_Job_Postings/B1_notebook.ipynb) | [Report PDF](B1_Fake_Job_Postings/report/70174782_B1_Report.pdf)
- **Pool C (Sequence-to-Sequence):** [`C2` — Abstractive News Summarisation (XSum)](C2_News_Summarisation/C2_notebook.ipynb) | [Report PDF](C2_News_Summarisation/report/70174782_C2_Report.pdf)

### Bonus Tasks (Remaining 6 Tasks)
| Pool | Task ID & Title | Notebook | Report |
| :--- | :--- | :--- | :--- |
| Pool A | `A2` — Concrete Compressive Strength | [`A2_notebook.ipynb`](A2_Concrete_Strength/A2_notebook.ipynb) | [`70174782_A2_Report.pdf`](A2_Concrete_Strength/report/70174782_A2_Report.pdf) |
| Pool A | `A3` — Dry Bean Variety Recognition | [`A3_notebook.ipynb`](A3_Dry_Beans/A3_notebook.ipynb) | [`70174782_A3_Report.pdf`](A3_Dry_Beans/report/70174782_A3_Report.pdf) |
| Pool B | `B2` — Wine Critic-Score Prediction | [`B2_notebook.ipynb`](B2_Wine_Reviews/B2_notebook.ipynb) | [`70174782_B2_Report.pdf`](B2_Wine_Reviews/report/70174782_B2_Report.pdf) |
| Pool B | `B3` — Clothing Review Star Ratings | [`B3_notebook.ipynb`](B3_Clothing_Reviews/B3_notebook.ipynb) | [`70174782_B3_Report.pdf`](B3_Clothing_Reviews/report/70174782_B3_Report.pdf) |
| Pool C | `C1` — English-to-Urdu NMT (OPUS-100) | [`C1_notebook.ipynb`](C1_English_Urdu_NMT/C1_notebook.ipynb) | [`70174782_C1_Report.pdf`](C1_English_Urdu_NMT/report/70174782_C1_Report.pdf) |
| Pool C | `C3` — Image Captioning (Flickr8k) | [`C3_notebook.ipynb`](C3_Image_Captioning/C3_notebook.ipynb) | [`70174782_C3_Report.pdf`](C3_Image_Captioning/report/70174782_C3_Report.pdf) |

---

## How to Run

### Pool A & Pool B (Local CPU)
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
See each task's `data/README.md` for dataset download instructions (Pool A loads via `sklearn` / `ucimlrepo`; Pool B downloads via `kagglehub` or Kaggle CLI). Execute any notebook top-to-bottom:
```bash
jupyter nbconvert --to notebook --execute --inplace <TaskFolder>/<TaskID>_notebook.ipynb
```

### Pool C (Google Colab / Kaggle T4 GPU)
Upload `C1_notebook.ipynb`, `C2_notebook.ipynb`, or `C3_notebook.ipynb` to Google Colab (Runtime -> T4 GPU) or Kaggle Notebooks (Accelerator -> GPU; attach `adityajn105/flickr8k` for `C3`), run all cells, and download the executed `.ipynb` and `figures/*.png` into the corresponding folder.

---

## AI Use Disclosure
See [`AI_DISCLOSURE.md`](AI_DISCLOSURE.md) for the complete AI-use disclosure across all nine tasks.
