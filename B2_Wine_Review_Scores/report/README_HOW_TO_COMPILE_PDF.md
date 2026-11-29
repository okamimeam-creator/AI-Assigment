# How to Compile the 2-Page Report PDF (`70179652_B2_Report.pdf`)

`70179652_B2_Report.pdf` has already been generated in A4 double-column layout via `report/gen_pdf_b2.py`. If you also wish to recompile `source/B2_Report.tex` in **Overleaf**:

1. Open [Overleaf](https://www.overleaf.com/) and create a **New Project → Blank Project**.
2. Upload the following folder layout so `\includegraphics{../../figures/...}` resolves automatically:
   ```text
   figures/
     fig1_eda_b2.png
     fig2_residuals_and_bands_b2.png
     fig3_ablation_and_words_b2.png
   report/
     source/
       B2_Report.tex
   ```
3. Set **Menu → Main document** to `report/source/B2_Report.tex` and click **Recompile**.
4. Verify the PDF is at most 2 pages of content, download it as `70179652_B2_Report.pdf`, and place it in `B2_Wine_Review_Scores/report/`.
