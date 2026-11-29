# B2 – Predicting Wine Critic Scores – Record File

- **Notebook:** `B2_notebook.ipynb` (executed top-to-bottom; removes 9,983 duplicates before splitting, runs EDA, 80/10/10 split, `ColumnTransformer` feature engineering, validation tuning, metadata vs. text vs. combined ablation, MAE by points band, and Ridge word coefficient analysis).
- **Best Model Result:** Ridge Regression (`alpha=1.0`, Combined features) — Test MAE: `1.1471`, Test RMSE: `1.4643`, Test $R^2$: `0.7758`.
- **Ablation (`Ridge`, `alpha=1.0`):** Metadata-only ($R^2 = 0.4393$), Text-only ($R^2 = 0.7161$), Combined ($R^2 = 0.7758$).
- **Figures:**
  - `figures/fig1_eda_b2.png`
  - `figures/fig2_residuals_and_bands_b2.png`
  - `figures/fig3_ablation_and_words_b2.png`
- **Report PDF:** `report/70179652_B2_Report.pdf` (A4 double-column).
- **LaTeX source:** `report/source/B2_Report.tex` (with compilation guide in `report/README_HOW_TO_COMPILE_PDF.md`).
- **Data:** `winemag-data-130k-v2.csv` downloaded to `data/` (ignored by `.gitignore`; documented in `data/README.md`).
- **AI disclosure:** Updated in `AI_DISCLOSURE.md`.

All components for Task B2 are present in the repository and comply with the assignment requirements.
