# AI-101 Machine Learning Assignment — Training ML Models on Three Data Modalities

**Course:** Introduction to Artificial Intelligence (AI-101) — Fall 2026  
**Department:** Department of Intelligent Systems, The University of Lahore  
**Instructor:** Dr. Muhammad Awais  

## Student Details

| Field | Details |
| :--- | :--- |
| **Student Name** | `Maryam Imran` |
| **Roll Number** | `70179652` |
| **Section** | `A` |
| **GitHub Repository** | `https://github.com/okamimeam-creator/AI-Assigment` |
| **Bonus (All 9 Tasks)** | `No` |

## Attempted Tasks

| Pool | Task ID | Task Title | Notebook | Report PDF |
| :--- | :--- | :--- | :--- | :--- |
| Pool A (Numerical) | **A1** | Breast Cancer Diagnosis from Cell-Nucleus Measurements | [A1_notebook.ipynb](A1_Breast_Cancer_Diagnosis/A1_notebook.ipynb) | [<RollNo>_A1_Report.pdf](A1_Breast_Cancer_Diagnosis/report/<RollNo>_A1_Report.pdf) |
| Pool A (Numerical, Bonus) | **A2** | Predicting Concrete Compressive Strength | [A2_notebook.ipynb](A2_Concrete_Strength/A2_notebook.ipynb) | [70179652_A2_Report.pdf](A2_Concrete_Strength/report/70179652_A2_Report.pdf) |
| Pool A (Numerical, Bonus) | **A3** | Dry Bean Variety Recognition from Shape Features | [A3_notebook.ipynb](A3_Dry_Bean_Varieties/A3_notebook.ipynb) | [70179652_A3_Report.pdf](A3_Dry_Bean_Varieties/report/70179652_A3_Report.pdf) |
| Pool B (Mixed) | **B1** | Detecting Fraudulent Job Postings (EMSCAD) | [B1_notebook.ipynb](B1_Fake_Job_Postings/B1_notebook.ipynb) | [<RollNo>_B1_Report.pdf](B1_Fake_Job_Postings/report/<RollNo>_B1_Report.pdf) |
| Pool B (Mixed, Bonus) | **B2** | Predicting Wine Critic Scores from Tasting Notes and Metadata | [B2_notebook.ipynb](B2_Wine_Review_Scores/B2_notebook.ipynb) | [70179652_B2_Report.pdf](B2_Wine_Review_Scores/report/70179652_B2_Report.pdf) |
| Pool C (Seq2Seq) | **C3** | Seq2Seq English-French Translation | [C3_notebook.ipynb](C3_Seq2Seq_Task/C3_notebook.ipynb) | [70179652_C3_Report.pdf](C3_Seq2Seq_Task/report/70179652_C3_Report.pdf) |

## Repository Structure

```text
AI101-ML-Assignment-<RollNo>/
├── README.md
├── AI_DISCLOSURE.md
├── requirements.txt
├── .gitignore
└── A1_Breast_Cancer_Diagnosis/
    ├── A1_notebook.ipynb
    ├── data/
    │   └── README.md
    ├── figures/
    │   ├── fig1_eda_class_and_correlation.png
    │   ├── fig2_roc_and_cm.png
    │   └── fig3_threshold_and_importance.png
    └── report/
        ├── <RollNo>_A1_Report.pdf
        └── source/
            └── A1_Report.tex
└── A2_Concrete_Strength/
    ├── A2_notebook.ipynb
    ├── data/
    │   └── README.md
    ├── figures/
    │   ├── fig1_eda_a2.png
    │   ├── fig2_pred_and_residuals_a2.png
    │   └── fig3_ablation_and_importance_a2.png
    └── report/
        ├── 70179652_A2_Report.pdf
        └── source/
            └── A2_Report.tex
└── A3_Dry_Bean_Varieties/
    ├── A3_notebook.ipynb
    ├── A3_RECORD.md
    ├── data/
    │   └── README.md
    ├── figures/
    │   ├── fig1_eda_a3.png
    │   └── fig2_cm_and_pca_a3.png
    └── report/
        ├── 70179652_A3_Report.pdf
        └── source/
            └── A3_Report.tex
└── B1_Fake_Job_Postings/
    ├── B1_notebook.ipynb
    ├── data/
    │   └── README.md
    ├── figures/
    │   ├── fig1_eda_b1.png
    │   ├── fig2_pr_and_cm_b1.png
    │   └── fig3_ablation_and_top_features_b1.png
    └── report/
        ├── <RollNo>_B1_Report.pdf
        └── source/
            └── B1_Report.tex
└── B2_Wine_Review_Scores/
    ├── B2_notebook.ipynb
    ├── B2_RECORD.md
    ├── data/
    │   └── README.md
    ├── figures/
    │   ├── fig1_eda_b2.png
    │   ├── fig2_residuals_and_bands_b2.png
    │   └── fig3_ablation_and_words_b2.png
    └── report/
        ├── 70179652_B2_Report.pdf
        └── source/
            └── B2_Report.tex
└── C3_Seq2Seq_Task/
    ├── C3_notebook.ipynb
    ├── C3_executed_fixed.ipynb
    ├── C3_RECORD.md
    ├── C3_report.md
    ├── data/
    │   └── README.md
    ├── figures/
    └── report/
        ├── 70179652_C3_Report.pdf
        └── source/
            └── C3_Report.tex
```

## How to Reproduce Locally

1. Clone the repository and create a Python 3.11+ virtual environment:
   ```bash
   git clone https://github.com/okamimeam-creator/AI-Assigment.git
   cd AI-Assigment
   python -m venv venv
   # Windows: venv\Scripts\activate
   # Linux/macOS: source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Run the Task A1 notebook top-to-bottom:
   ```bash
   cd A1_Breast_Cancer_Diagnosis
   jupyter nbconvert --to notebook --execute --inplace A1_notebook.ipynb
   ```
   No external dataset download is needed for Task A1 (`sklearn.datasets.load_breast_cancer()` is loaded automatically).
