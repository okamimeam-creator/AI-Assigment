# A3 – Dry Bean Variety Recognition – Record File

- **Notebook:** `A3_notebook.ipynb` (executed top-to-bottom; runs EDA, stratified 70/15/15 split, validation tuning, `class_weight=None` vs. `balanced` study, PCA dimensionality ablation for $k \in \{2,4,8,16\}$, and test evaluation).
- **Best Model Result:** SVM-RBF (`C=50.0`, `class_weight=None`) — Test Accuracy: `0.9265`, Test Macro-F1: `0.9366`, Test Weighted-F1: `0.9265`.
- **PCA Study:** `k = 8` components capture `99.93%` variance and retain `100.00%` of the best Macro-F1 (`0.9366`).
- **Figures:**
  - `figures/fig1_eda_a3.png`
  - `figures/fig2_cm_and_pca_a3.png`
- **Report PDF:** `report/70179652_A3_Report.pdf` (2 pages, A4 double-column).
- **LaTeX source:** `report/source/A3_Report.tex` (with compilation guide in `report/README_HOW_TO_COMPILE_PDF.md`).
- **Data:** Downloaded in memory from UCI (`dry+bean+dataset.zip`, ID 602); documented in `data/README.md`.
- **AI disclosure:** Updated in `AI_DISCLOSURE.md`.

All components for Task A3 are present in the repository and comply with the assignment requirements.
