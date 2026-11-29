# How to Compile the 2-Page Report PDF (`70179652_A3_Report.pdf`)

`70179652_A3_Report.pdf` has already been generated in A4 double-column layout via `report/gen_pdf_a3.py`. If you also wish to recompile `source/A3_Report.tex` in **Overleaf**:

1. Open [Overleaf](https://www.overleaf.com/) and create a **New Project → Blank Project**.
2. Upload the following folder layout so `\includegraphics{../../figures/...}` resolves automatically:
   ```text
   figures/
     fig1_eda_a3.png
     fig2_cm_and_pca_a3.png
   report/
     source/
       A3_Report.tex
   ```
3. Set **Menu → Main document** to `report/source/A3_Report.tex` and click **Recompile**.
4. Verify the PDF is at most 2 pages of content, download it as `70179652_A3_Report.pdf`, and place it in `A3_Dry_Bean_Varieties/report/`.
