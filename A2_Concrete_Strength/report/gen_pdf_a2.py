"""Generate 70179652_A2_Report.pdf in A4 two-column IEEE-like layout using reportlab."""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
    Table, TableStyle, Image, NextPageTemplate, PageBreak, FrameBreak
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "figures"))
OUT_PDF = os.path.join(BASE_DIR, "70179652_A2_Report.pdf")

W, H = A4
MARGIN_L = 1.3 * cm
MARGIN_R = 1.3 * cm
MARGIN_T = 1.3 * cm
MARGIN_B = 1.3 * cm
GAP = 0.55 * cm
COL_W = (W - MARGIN_L - MARGIN_R - GAP) / 2.0
HEADER_H = 1.9 * cm

def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.grey)
    canvas.drawRightString(W - MARGIN_R, 0.8 * cm, f"AI-101 ML Assignment | Task A2 | Page {doc.page}")
    canvas.restoreState()

# Page 1: Full-width header frame + 2 columns below
p1_header = Frame(MARGIN_L, H - MARGIN_T - HEADER_H, W - MARGIN_L - MARGIN_R, HEADER_H,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="p1_hdr")
p1_col1 = Frame(MARGIN_L, MARGIN_B, COL_W, H - MARGIN_T - HEADER_H - MARGIN_B - 0.15*cm,
                leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="p1_c1")
p1_col2 = Frame(MARGIN_L + COL_W + GAP, MARGIN_B, COL_W, H - MARGIN_T - HEADER_H - MARGIN_B - 0.15*cm,
                leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="p1_c2")

# Page 2 & 3: 2 full-height columns
p2_col1 = Frame(MARGIN_L, MARGIN_B, COL_W, H - MARGIN_T - MARGIN_B,
                leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="p2_c1")
p2_col2 = Frame(MARGIN_L + COL_W + GAP, MARGIN_B, COL_W, H - MARGIN_T - MARGIN_B,
                leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="p2_c2")

doc = BaseDocTemplate(OUT_PDF, pagesize=A4)
doc.addPageTemplates([
    PageTemplate(id="FirstPage", frames=[p1_header, p1_col1, p1_col2], onPage=on_page),
    PageTemplate(id="LaterPages", frames=[p2_col1, p2_col2], onPage=on_page),
])

title_st = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=13, leading=15, alignment=TA_CENTER, spaceAfter=3)
sub_st   = ParagraphStyle("sub",   fontName="Helvetica", fontSize=8.5, leading=10.5, alignment=TA_CENTER, spaceAfter=2)
h1_st    = ParagraphStyle("h1",    fontName="Helvetica-Bold", fontSize=9.5, leading=11.5, spaceBefore=5, spaceAfter=2)
h2_st    = ParagraphStyle("h2",    fontName="Helvetica-Bold", fontSize=8.8, leading=10.5, spaceBefore=3, spaceAfter=1.5)
body_st  = ParagraphStyle("body",  fontName="Helvetica", fontSize=8.3, leading=10.2, alignment=TA_JUSTIFY, spaceAfter=3)
cap_st   = ParagraphStyle("cap",   fontName="Helvetica-Oblique", fontSize=7.3, leading=8.8, alignment=TA_CENTER, spaceAfter=4)
tbl_st   = ParagraphStyle("tbl",   fontName="Helvetica-Bold", fontSize=7.5, leading=9, alignment=TA_CENTER, spaceBefore=3, spaceAfter=2)

def make_table(data, col_widths):
    t = Table(data, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.8),
        ("LEADING", (0, 0), (-1, -1), 8.2),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    return t

story = [
    Paragraph("Task A2 — Predicting Concrete Compressive Strength", title_st),
    Paragraph("Maryam Imran &nbsp;|&nbsp; Roll No.: 70179652 &nbsp;|&nbsp; Section: A", sub_st),
    Paragraph("Repository: https://github.com/okamimeam-creator/AI-Assigment", sub_st),
    FrameBreak(),
    NextPageTemplate("LaterPages"),

    Paragraph("1. Introduction", h1_st),
    Paragraph(
        "Laboratory testing of concrete compressive strength takes up to 28 days, delaying structural engineering "
        "decisions. Predicting strength directly from mix proportions and curing age enables rapid quality control. "
        "We evaluate five regression models on the UCI Concrete Compressive Strength dataset with and without "
        "domain-engineered features, finding that tuned Gradient Boosting on engineered features achieves the best "
        "test performance (RMSE = 4.18 MPa, MAE = 2.74 MPa, R<sup>2</sup> = 0.9322).", body_st),

    Paragraph("2. Problem Statement", h1_st),
    Paragraph(
        "Given input features x in R<sup>8</sup> describing seven mix ingredients (kg/m<sup>3</sup>) and curing age (days), "
        "the task is supervised regression to predict continuous compressive strength y (MPa). Performance is evaluated "
        "using RMSE, MAE, and R<sup>2</sup>. The core challenge is strong non-linearity: hydration causes strength to rise "
        "rapidly during early curing and level off, while depending inversely on the water-to-cement ratio.", body_st),

    Paragraph("3. Dataset Used", h1_st),
    Paragraph(
        "We use the Concrete Compressive Strength dataset (UCI ID 165 / OpenML ID 4353, CC BY 4.0) [1], comprising "
        "1,030 samples and 8 numeric features: Cement, Blast Furnace Slag, Fly Ash, Water, Superplasticizer, Coarse "
        "Aggregate, Fine Aggregate (kg/m<sup>3</sup>), and Age (days). Target strength spans 2.33–82.60 MPa with zero "
        "missing values. We engineer two domain features: Water_Cement_Ratio = Water / Cement and Log_Age = ln(Age).", body_st),

    Paragraph("4. Dataset Statistics", h1_st),
    Paragraph(
        "Table 1 summarises key features. Notably, Age is strongly right-skewed (skew = 3.27, range 1–365 d, median 28 d). "
        "Cement (r = 0.498), Superplasticizer (r = 0.366), and Age (r = 0.329) correlate positively with strength, while "
        "Water (r = -0.290) correlates negatively. Fig. 1 visualises Age skewness and non-linear strength trends.", body_st),

    Paragraph("Table 1: Dataset Summary (N=1,030; 824 Train / 206 Test)", tbl_st),
    make_table([
        ["Feature", "Mean", "Std", "Median", "Skew"],
        ["Cement (kg/m3)", "281.17", "104.51", "272.90", "0.51"],
        ["Slag (kg/m3)", "73.90", "86.28", "22.00", "0.80"],
        ["Water (kg/m3)", "181.57", "21.35", "185.00", "0.08"],
        ["Age (days)", "45.66", "63.17", "28.00", "3.27"],
        ["Strength (MPa)", "35.82", "16.71", "34.45", "0.42"],
    ], [COL_W*0.38, COL_W*0.15, COL_W*0.15, COL_W*0.17, COL_W*0.15]),
    Spacer(1, 3),
    Image(os.path.join(FIG_DIR, "fig1_eda_a2.png"), width=COL_W, height=COL_W*0.72),
    Paragraph("Fig. 1: EDA — Age skew, Strength distribution, and non-linear trends.", cap_st),

    Paragraph("5. Methodology", h1_st),
    Paragraph("5.1 Learning Setting", h2_st),
    Paragraph(
        "We compare five supervised regressors: Linear Regression (baseline), Polynomial + Ridge Regression, "
        "Random Forest, Gradient Boosting, and MLPRegressor.", body_st),
    Paragraph("5.2 Data Split Approach", h2_st),
    Paragraph(
        "Data is split 80/20 into 824 training and 206 test samples (random_state=42). StandardScaler and "
        "PolynomialFeatures sit inside scikit-learn Pipelines fitted only on training folds during 5-fold CV "
        "(KFold, shuffle=True, seed=42), preventing leakage. The test set is evaluated once.", body_st),
    Paragraph("5.3 Parameter Settings", h2_st),
    Paragraph(
        "5-fold CV GridSearchCV (scoring=RMSE) tuned: Poly+Ridge degree in {2,3}, alpha in {0.1..100} (best: 3, 0.1); "
        "Random Forest n_estimators in {150,300}, max_depth in {None,10,16}, min_samples_leaf in {1,2}; Gradient "
        "Boosting n_estimators in {200,400}, max_depth in {3,4}, lr in {0.05,0.1} (best: 400, 4, 0.1); MLPRegressor "
        "(64,32, early stopping) alpha in {0.001,0.01,0.1} (best: 0.001 eng / 0.1 raw).", body_st),

    Paragraph("6. Results and Analysis", h1_st),
    Paragraph(
        "Table 2 reports 5-fold CV RMSE and test MAE, RMSE, and R<sup>2</sup> across raw (8) and engineered (10) feature sets. "
        "Gradient Boosting on engineered features achieves the best test RMSE (4.18 MPa) and R<sup>2</sup> (0.9322). "
        "Fig. 2 shows tight predicted-vs-actual alignment and centred residuals; Fig. 3 compares raw vs. engineered RMSE "
        "and feature importances.", body_st),

    Paragraph("Table 2: 5-Fold CV RMSE and Test Metrics (Raw vs. Engineered)", tbl_st),
    make_table([
        ["Set", "Model", "CV RMSE", "MAE", "RMSE", "R2"],
        ["Raw", "Linear Reg.", "10.63+-0.48", "7.75", "9.80", "0.628"],
        ["Raw", "Poly+Ridge", "6.24+-0.51", "4.93", "6.62", "0.830"],
        ["Raw", "Rand. Forest", "5.28+-0.40", "3.79", "5.54", "0.881"],
        ["Raw", "Grad. Boost", "4.81+-0.49", "2.84", "4.40", "0.925"],
        ["Raw", "MLPRegressor", "6.16+-0.70", "4.68", "5.94", "0.863"],
        ["Eng", "Linear Reg.", "7.06+-0.53", "5.29", "6.56", "0.833"],
        ["Eng", "Poly+Ridge", "5.07+-0.49", "4.19", "5.92", "0.864"],
        ["Eng", "Rand. Forest", "5.29+-0.30", "3.71", "5.41", "0.886"],
        ["Eng", "Grad. Boost*", "4.77+-0.37", "2.74", "4.18", "0.932"],
        ["Eng", "MLPRegressor", "5.50+-0.79", "4.06", "5.48", "0.884"],
    ], [COL_W*0.11, COL_W*0.25, COL_W*0.22, COL_W*0.13, COL_W*0.14, COL_W*0.15]),
    Spacer(1, 3),
    Image(os.path.join(FIG_DIR, "fig2_pred_and_residuals_a2.png"), width=COL_W, height=COL_W*0.42),
    Paragraph("Fig. 2: Predicted vs. Actual and Residuals (Gradient Boosting, Engineered).", cap_st),
    Image(os.path.join(FIG_DIR, "fig3_ablation_and_importance_a2.png"), width=COL_W, height=COL_W*0.40),
    Paragraph("Fig. 3: Raw vs. Engineered RMSE and Gradient Boosting Feature Importance.", cap_st),

    Paragraph(
        "<b>Why linear baseline under-performs:</b> Linear Regression assumes additive linearity, violated by "
        "logarithmic hydration over age and non-linear water-cement interactions. "
        "<b>Engineered features impact:</b> Adding Water_Cement_Ratio and Log_Age cuts Linear Regression RMSE from "
        "9.80 to 6.56 MPa and boosts Poly+Ridge and MLPRegressor; tree models gain modestly since monotonic single-feature "
        "transforms preserve split orderings. "
        "<b>Largest errors &amp; engineering insight:</b> Mean absolute errors are lowest on mature concrete (&gt;29 d: "
        "1.97–2.19 MPa) and higher on 8–28 d (3.14 MPa, max 19.66 MPa) and &le;7 d (2.77 MPa). Feature importance "
        "confirms Age/Log_Age, Cement, and Water_Cement_Ratio dominate strength.", body_st),

    Paragraph("7. Conclusion", h1_st),
    Paragraph(
        "Domain feature engineering (Log_Age, Water_Cement_Ratio) substantially improves parametric models, while tuned "
        "Gradient Boosting achieves R<sup>2</sup> = 0.9322 (RMSE = 4.18 MPa). Future work could add quantile regression "
        "for uncertainty bounds on early-age mixes.", body_st),

    Paragraph("AI Use Disclosure", h1_st),
    Paragraph(
        "I used an AI coding assistant (Google Antigravity) for boilerplate scikit-learn pipeline code, matplotlib "
        "figure styling, and report layout formatting. All code and report sections were verified by executing "
        "A2_notebook.ipynb top-to-bottom and checking every reported number against notebook outputs.", body_st),

    Paragraph("References", h1_st),
    Paragraph(
        "[1] I.-C. Yeh, \"Modeling of strength of high-performance concrete using artificial neural networks,\" "
        "<i>Cement and Concrete Research</i>, vol. 28, no. 12, pp. 1797–1808, 1998.", body_st),
]

doc.build(story)
print("Generated:", OUT_PDF)
