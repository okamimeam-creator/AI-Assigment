# AI Use Disclosure

## Task A1 — Breast Cancer Diagnosis from Cell-Nucleus Measurements

I used an AI coding assistant (Google Antigravity / Gemini) for boilerplate Python plotting code, structuring the scikit-learn `Pipeline` and `GridSearchCV` workflow, and formatting the LaTeX report layout. The following parts were generated or substantially assisted by AI: `A1_Breast_Cancer_Diagnosis/A1_notebook.ipynb` (helper code structure and matplotlib figure styling) and `A1_Breast_Cancer_Diagnosis/report/source/A1_Report.tex` (LaTeX formatting and section templates). I verified this content by executing every cell of the notebook from top to bottom in Python, inspecting all confusion matrices, cross-validation scores, threshold-study outputs, and collinearity ablation results, and checking every reported number against the notebook output and scikit-learn documentation.

All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.

---

## Task B1 — Detecting Fraudulent Job Postings (EMSCAD)

I used an AI coding assistant (Google Antigravity / Gemini) for boilerplate `ColumnTransformer` preprocessing code, matplotlib plotting syntax, and LaTeX report formatting. The following parts were generated or substantially assisted by AI: `B1_Fake_Job_Postings/B1_notebook.ipynb` (pipeline helper functions and figure layout) and `B1_Fake_Job_Postings/report/source/B1_Report.tex` (LaTeX formatting and table structure). I verified this content by executing the entire notebook top-to-bottom on the 17,880-row EMSCAD dataset, checking all validation threshold selections, test-set PR-AUC/F1 metrics, ablation outputs, and concrete false-positive examples against the executed outputs and scikit-learn documentation.

All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.


---

## Task A2 — Predicting Concrete Compressive Strength

I used an AI coding assistant (Google Antigravity) for boilerplate `scikit-learn` pipeline code, matplotlib figure styling, and report layout formatting. The following parts were generated or substantially assisted by AI: `A2_Concrete_Strength/A2_notebook.ipynb` (pipeline structure and plotting) and `A2_Concrete_Strength/report/source/A2_Report.tex` (LaTeX formatting). I verified this content by executing every cell of `A2_notebook.ipynb` top-to-bottom on the 1,030-sample UCI Concrete dataset, checking all 5-fold CV scores, raw vs. engineered feature comparisons, residual plots, and error breakdowns against the executed outputs.

All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.


---

## Task A3 — Dry Bean Variety Recognition from Shape Features

I used an AI coding assistant (Google Antigravity) for boilerplate `scikit-learn` pipeline code, matplotlib figure styling, and report layout formatting. The following parts were generated or substantially assisted by AI: `A3_Dry_Bean_Varieties/A3_notebook.ipynb` (pipeline structure and plotting) and `A3_Dry_Bean_Varieties/report/source/A3_Report.tex` (LaTeX formatting). I verified this content by executing every cell of `A3_notebook.ipynb` top-to-bottom on the 13,611-sample UCI Dry Bean dataset, checking all validation-tuned metrics, `class_weight=None` vs. `balanced` comparisons, 7×7 confusion matrix, and PCA dimensionality ablation ($k \in \{2,4,8,16\}$) against the executed outputs.

All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.


---

## Task B2 — Predicting Wine Critic Scores from Tasting Notes and Metadata

I used an AI coding assistant (Google Antigravity) for boilerplate `ColumnTransformer` preprocessing code, matplotlib figure styling, and report layout formatting. The following parts were generated or substantially assisted by AI: `B2_Wine_Review_Scores/B2_notebook.ipynb` (pipeline structure and plotting) and `B2_Wine_Review_Scores/report/source/B2_Report.tex` (LaTeX formatting). I verified this content by executing every cell of `B2_notebook.ipynb` top-to-bottom on the 119,988 de-duplicated WineEnthusiast reviews, checking all ablation metrics, MAE per points band, residual plots, and Ridge TF-IDF word coefficients against the executed outputs.

All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.
