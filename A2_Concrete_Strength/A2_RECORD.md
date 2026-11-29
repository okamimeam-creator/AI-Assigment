# A2 – Predicting Concrete Compressive Strength – Record File

- **Notebook:** `A2_notebook.ipynb` (executed top-to-bottom; runs EDA, raw vs. engineered feature engineering, 5-fold CV tuning, test evaluation, residual diagnostics, and age-group error analysis).
- **Best Model Result:** Gradient Boosting Regressor (Engineered 10-feature set) — 5-fold CV RMSE: `4.77 ± 0.37 MPa`, Test MAE: `2.74 MPa`, Test RMSE: `4.18 MPa`, Test $R^2$: `0.9322`.
- **Figures:**
  - `figures/fig1_eda_a2.png`
  - `figures/fig2_pred_and_residuals_a2.png`
  - `figures/fig3_ablation_and_importance_a2.png`
- **Report PDF:** `report/70179652_A2_Report.pdf` (2 pages, A4 double-column).
- **LaTeX source:** `report/source/A2_Report.tex` (with compilation guide in `report/README_HOW_TO_COMPILE_PDF.md`).
- **Data:** Loaded directly via `sklearn.datasets.fetch_openml(data_id=4353)` (UCI Concrete Compressive Strength, ID 165); documented in `data/README.md`.
- **AI disclosure:** Updated in `AI_DISCLOSURE.md`.

All components for Task A2 are present in the repository and comply with the assignment requirements.
