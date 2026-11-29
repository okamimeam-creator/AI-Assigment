# How to Compile the 2-Page Report PDF (`<RollNo>_A1_Report.pdf`)

`pdflatex` is not installed locally on this machine, so compile `source/A1_Report.tex` in **Overleaf** (as recommended in Section 6 of the assignment PDF):

1. Open [Overleaf](https://www.overleaf.com/) and create a **New Project → Blank Project**.
2. Upload `source/A1_Report.tex` into a `report/source/` folder (or upload `A1_Report.tex` to the root and adjust the two `\includegraphics` paths from `../../figures/...` to `figures/...` if you upload `figures/` to the root).
   - Easiest folder layout in Overleaf:
     ```text
     figures/
       fig1_eda_class_and_correlation.png
       fig2_roc_and_cm.png
     report/
       source/
         A1_Report.tex
     ```
     With that exact Overleaf folder layout, `\includegraphics{../../figures/...}` compiles immediately with zero path edits!
3. Replace `[Student Name]`, `[Roll Number]`, `[Section]`, and `<username>` / `<RollNo>` in `A1_Report.tex` with your actual details.
4. Set **Menu → Main document** to `report/source/A1_Report.tex` and click **Recompile**.
5. Verify the PDF is **at most 2 pages of content** (AI Use Disclosure and References may spill onto page 3 if needed, though this compact layout fits on 2 pages).
6. Download the compiled PDF, rename it `<YourRollNo>_A1_Report.pdf`, and place it inside `A1_Breast_Cancer_Diagnosis/report/`.
