# How to Compile the 2-Page Report PDF (`70179652_A2_Report.pdf`)

`70179652_A2_Report.pdf` has already been generated in A4 double-column layout via `report/gen_pdf_a2.py`. If you also wish to recompile `source/A2_Report.tex` in **Overleaf**:

1. Open [Overleaf](https://www.overleaf.com/) and create a **New Project → Blank Project**.
2. Upload the following folder layout so `\includegraphics{../../figures/...}` resolves automatically:
   ```text
   figures/
     fig1_eda_a2.png
     fig2_pred_and_residuals_a2.png
     fig3_ablation_and_importance_a2.png
   report/
     source/
       A2_Report.tex
   ```
3. Set **Menu → Main document** to `report/source/A2_Report.tex` and click **Recompile**.
4. Verify the PDF is at most 2 pages of content (with AI Use Disclosure and References), download it as `70179652_A2_Report.pdf`, and place it in `A2_Concrete_Strength/report/`.
