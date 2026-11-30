# How to Compile `70179652_B3_Report.pdf` from LaTeX Source

## Prerequisites

- A working LaTeX distribution: **TeX Live** (Linux/macOS) or **MiKTeX** (Windows)
- Required packages (all included in standard distributions):
  `geometry`, `amsmath`, `graphicx`, `booktabs`, `hyperref`, `titlesec`, `caption`

## Compilation Steps

```bash
# Navigate to the report source directory
cd B3_Fake_News_Detection/report/source

# Two-pass compilation to resolve cross-references
pdflatex B3_Report.tex
pdflatex B3_Report.tex

# Move to the report directory
mv B3_Report.pdf ../70179652_B3_Report.pdf
```

## Alternative: Use the ReportLab Generator

A pre-compiled PDF is provided at `report/70179652_B3_Report.pdf`, generated with ReportLab.
To regenerate it without LaTeX:

```bash
python report/gen_pdf_b3.py
```

## Notes

- Figures are referenced relative to the LaTeX source as `../../figures/fig*.png`
- The document class is `twocolumn` A4, 10pt, with tight margins for a 2-page target
