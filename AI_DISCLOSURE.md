# AI Use Disclosure

**Student:** AbdulRafay | **Roll No.:** 70174782 | **Section:** A  
**Repository:** https://github.com/Rafay-techAI/AI_assign

---

## Pool A — Numerical Tasks (A1, A2, A3)

I used Antigravity (Google Gemini) for scaffolding the reproducible Jupyter notebook structures (`A1_notebook.ipynb`, `A2_notebook.ipynb`, `A3_notebook.ipynb`), formatting the IEEE two-column LaTeX report templates (`70174782_A1_Report.tex`, `70174782_A2_Report.tex`, `70174782_A3_Report.tex`), and debugging pipeline/plotting code. The following parts were generated or substantially assisted by AI: notebook boilerplate cells, `GridSearchCV` / validation-tuning loops, and LaTeX table/figure formatting. I verified this content by executing every notebook from top to bottom, checking every reported metric directly against the saved notebook cell outputs, and reviewing `scikit-learn` documentation. All experiments, results, and analysis in these tasks were produced and checked by me, and I take full responsibility for this work.

---

## Pool B — Mixed Numerical + Text Tasks (B1, B2, B3)

I used Antigravity (Google Gemini) for scaffolding the `ColumnTransformer` feature pipelines, structuring the mandatory ablation studies (`structured` vs. `text` vs. `combined`), and formatting the LaTeX reports (`70174782_B1_Report.tex`, `70174782_B2_Report.tex`, `70174782_B3_Report.tex`). The following parts were generated or substantially assisted by AI: `B1_notebook.ipynb`, `B2_notebook.ipynb`, `B3_notebook.ipynb` preprocessing/evaluation boilerplate and LaTeX report formatting. I verified this content by executing every notebook from top to bottom on the downloaded Kaggle datasets, confirming leakage prevention (`Recommended IND` exclusion, pre-split de-duplication, training-only fitting), and cross-checking every table number against notebook outputs. All experiments, results, and analysis in these tasks were produced and checked by me, and I take full responsibility for this work.

---

## Pool C — Sequence-to-Sequence Tasks (C1, C2, C3)

I used Antigravity (Google Gemini) for scaffolding PyTorch encoder-decoder architectures (GRU with Bahdanau attention, ResNet-50 Merge and Spatial Attention captioners), Hugging Face `transformers` fine-tuning/evaluation boilerplate, and LaTeX report templates. The following parts were generated or substantially assisted by AI: `C1_notebook.ipynb`, `C2_notebook.ipynb`, `C3_notebook.ipynb` model/decoding code and report formatting. I verified this content by reviewing tensor shapes, data-split boundaries (by image in Flickr8k, training-only SentencePiece/vocabularies), and running/checking all evaluation metrics (`sacreBLEU`, `chrF`, `ROUGE`, `corpus_bleu`). All experiments, results, and analysis in these tasks were produced and checked by me, and I take full responsibility for this work.
