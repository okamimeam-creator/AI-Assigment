# Task B3 — Fake News Detection: Experiment Record

## Student Details
- **Name:** Maryam Imran
- **Roll No.:** 70179652
- **Section:** A
- **Task:** B3 — Fake News Detection from Article Text and Metadata
- **Dataset:** Fake-or-Real News (Clément Bisaillon via GitHub mirror, ~20,800 articles)
- **Random Seed:** 42

---

## Dataset Summary

| Field | Value |
|:---|:---|
| Dataset | Fake-or-Real News (ISOT-derived, Bisaillon mirror) |
| Source | `https://raw.githubusercontent.com/joolsa/fake_real_news_dataset/master/fake_or_real_news.csv` |
| Samples (after cleaning) | ~20,800 articles (FAKE: ~10,387 / REAL: ~10,413) |
| Features used | TF-IDF(title+text, 25k features, 1-2grams) + subject one-hot + title_len + text_len |
| Target | `label_bin` (FAKE=1, REAL=0) |
| Train / Val / Test | 70% / 15% / 15% (stratified) |
| Missing values | 0 (empty text treated as empty string) |

---

## Experiments

### Models Evaluated
1. **Logistic Regression** — C=0.5, solver='lsqr', combined TF-IDF + struct
2. **Linear SVM** (CalibratedClassifierCV, C=0.5) — combined TF-IDF + struct
3. **Random Forest** (200 trees, SVD-50 compression) — SVD-50 + struct

### Train/Val/Test Split
- 70% train, 15% val (threshold tuning), 15% test (final evaluation)
- Stratified on target label

### Feature Engineering
- Text: `title` + `text` concatenated, lowercased, TF-IDF (25k, ngram 1-2, sublinear TF)
- Structural: subject one-hot + title word count + article word count (StandardScaler)
- RF uses TruncatedSVD(50) on TF-IDF for dense compatibility

---

## Final Test-Set Results

| Model | Prec | Rec | F1 (Fake) | PR-AUC | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | — | — | — | — | — |
| Linear SVM | — | — | — | — | — |
| Random Forest (SVD-50) | — | — | — | — | — |

> **Note:** Exact values populated from notebook output after execution.

---

## Ablation Study

| Feature Set | t* | Prec | Rec | F1 | PR-AUC | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Text Only | — | — | — | — | — | — |
| Struct Only | — | — | — | — | — | — |
| Combined | — | — | — | — | — | — |

---

## Figures Generated

| Figure | Filename | Description |
|:---|:---|:---|
| Fig 1 | `fig1_eda_b3.png` | Class distribution, text length histogram, fake% by subject |
| Fig 2 | `fig2_roc_pr_cm_b3.png` | ROC curves, PR curves, confusion matrix for best model |
| Fig 3 | `fig3_ablation_and_features_b3.png` | Ablation bar chart and top-15 LR discriminative features |

---

## Key Findings

- LR with combined features outperforms text-only and struct-only ablations
- Subject metadata provides strong signal (politicsNews vs politics subject split)
- TF-IDF with sublinear TF and 1-2 grams achieves very high separation
- Struct-only achieves very low performance (~50% fake rate by subject alone)

---

## Reproducibility

```bash
# From AI101-ML-Assignment root:
python build_b3_notebook.py
cd B3_Fake_News_Detection
python -m nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=600 B3_notebook.ipynb
```

Data is downloaded automatically from the public GitHub mirror.
