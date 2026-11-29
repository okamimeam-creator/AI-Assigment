"""Generate 70179652_A3_Report.pdf in A4 two-column IEEE-like layout using reportlab."""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
    Table, TableStyle, Image, NextPageTemplate, FrameBreak
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "figures"))
OUT_PDF = os.path.join(BASE_DIR, "70179652_A3_Report.pdf")

W, H = A4
MARGIN_L, MARGIN_R, MARGIN_T, MARGIN_B = 1.3 * cm, 1.3 * cm, 1.3 * cm, 1.3 * cm
GAP = 0.55 * cm
COL_W = (W - MARGIN_L - MARGIN_R - GAP) / 2.0
HEADER_H = 1.9 * cm

def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.grey)
    canvas.drawRightString(W - MARGIN_R, 0.8 * cm, f"AI-101 ML Assignment | Task A3 | Page {doc.page}")
    canvas.restoreState()

p1_header = Frame(MARGIN_L, H - MARGIN_T - HEADER_H, W - MARGIN_L - MARGIN_R, HEADER_H,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="p1_hdr")
p1_col1 = Frame(MARGIN_L, MARGIN_B, COL_W, H - MARGIN_T - HEADER_H - MARGIN_B - 0.15*cm,
                leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="p1_c1")
p1_col2 = Frame(MARGIN_L + COL_W + GAP, MARGIN_B, COL_W, H - MARGIN_T - HEADER_H - MARGIN_B - 0.15*cm,
                leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="p1_c2")
p2_col1 = Frame(MARGIN_L, MARGIN_B, COL_W, H - MARGIN_T - MARGIN_B,
                leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="p2_c1")
p2_col2 = Frame(MARGIN_L + COL_W + GAP, MARGIN_B, COL_W, H - MARGIN_T - MARGIN_B,
                leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="p2_c2")

doc = BaseDocTemplate(OUT_PDF, pagesize=A4)
doc.addPageTemplates([
    PageTemplate(id="FirstPage", frames=[p1_header, p1_col1, p1_col2], onPage=on_page),
    PageTemplate(id="LaterPages", frames=[p2_col1, p2_col2], onPage=on_page),
])

title_st = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=12.5, leading=14.5, alignment=TA_CENTER, spaceAfter=3)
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
    Paragraph("Task A3 — Dry Bean Variety Recognition from Shape Features", title_st),
    Paragraph("Maryam Imran &nbsp;|&nbsp; Roll No.: 70179652 &nbsp;|&nbsp; Section: A", sub_st),
    Paragraph("Repository: https://github.com/okamimeam-creator/AI-Assigment", sub_st),
    FrameBreak(),
    NextPageTemplate("LaterPages"),

    Paragraph("1. Introduction", h1_st),
    Paragraph(
        "Automated seed sorting requires accurate classification of dry-bean varieties from computer-vision shape "
        "measurements. We evaluate four classifier families on the 13,611-sample UCI Dry Bean dataset, comparing "
        "class-weighting strategies and PCA dimensionality reduction. A validation-tuned RBF-kernel SVM achieves the "
        "best test performance (Accuracy = 92.65%, Macro-F1 = 0.9366), while 8 PCA components retain 100% of "
        "full-feature Macro-F1.", body_st),

    Paragraph("2. Problem Statement", h1_st),
    Paragraph(
        "Given a 16-dimensional numeric shape vector x in R<sup>16</sup>, the task is supervised 7-class classification "
        "into registered dry-bean varieties (BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SEKER, SIRA). Because classes "
        "are imbalanced (522 to 3,546 samples), the primary metric is Macro-F1 alongside Accuracy and Weighted-F1.", body_st),

    Paragraph("3. Dataset Used", h1_st),
    Paragraph(
        "We use the Dry Bean Dataset (UCI ID 602, CC BY 4.0) [1], containing 13,611 grain images reduced to 12 "
        "dimensional features (Area, Perimeter, axis lengths, Eccentricity, ConvexArea, EquivDiameter, Extent, "
        "Solidity, Roundness, Compactness) and 4 shape factors, with zero missing values.", body_st),

    Paragraph("4. Dataset Statistics", h1_st),
    Paragraph(
        "Class counts are imbalanced: DERMASON (3,546), SIRA (2,636), SEKER (2,027), HOROZ (1,928), CALI (1,630), "
        "BARBUNYA (1,322), and BOMBAY (522). ANOVA F-scores identify Area, ConvexArea, EquivDiameter, Perimeter, and "
        "MinorAxisLength as the top five discriminative features. Fig. 1 shows class imbalance, feature collinearity, "
        "per-class boxplots, and 2D PCA separation.", body_st),
    Image(os.path.join(FIG_DIR, "fig1_eda_a3.png"), width=COL_W, height=COL_W*0.72),
    Paragraph("Fig. 1: EDA — class counts, 2D PCA scatter, correlation matrix, and top-5 boxplots.", cap_st),

    Paragraph("5. Methodology", h1_st),
    Paragraph("5.1 Learning Setting", h2_st),
    Paragraph(
        "We compare four supervised classifiers: Multinomial Logistic Regression, RBF-kernel SVM, Random Forest, "
        "and MLPClassifier ((64, 32) with early stopping).", body_st),
    Paragraph("5.2 Data Split Approach", h2_st),
    Paragraph(
        "We apply a stratified 70/15/15 split (random_state=42) into 9,527 training, 2,042 validation, and 2,042 "
        "test samples. StandardScaler and PCA are fitted strictly on the training split inside Pipelines.", body_st),
    Paragraph("5.3 Parameter Settings", h2_st),
    Paragraph(
        "Hyperparameters were tuned on validation Macro-F1: LogReg C in {0.1,1,10} (best 10.0); SVM-RBF C in {1,10,50} "
        "(best 50.0 cw=None, 10.0 cw=balanced); RandomForest (200 trees) max_depth in {12,None}; MLP alpha in {1e-4,1e-2} "
        "(best 1e-4). Linear/SVM/RF were tested with class_weight=None vs. balanced.", body_st),

    Paragraph("6. Results and Analysis", h1_st),
    Paragraph("Table 1: Test-Set Comparison (N = 2,042)", tbl_st),
    make_table([
        ["Model", "Params", "Acc", "Macro-F1", "W-F1"],
        ["SVM-RBF (cw=None)*", "C=50.0", "0.9265", "0.9366", "0.9265"],
        ["SVM-RBF (cw=bal.)", "C=10.0", "0.9236", "0.9353", "0.9238"],
        ["RandomForest (None)", "depth=None", "0.9207", "0.9325", "0.9206"],
        ["MLPClassifier", "alpha=1e-4", "0.9207", "0.9319", "0.9206"],
        ["LogReg (cw=None)", "C=10.0", "0.9182", "0.9304", "0.9184"],
        ["RandomForest (bal.)", "depth=12", "0.9163", "0.9295", "0.9164"],
        ["LogReg (cw=bal.)", "C=10.0", "0.9123", "0.9275", "0.9127"],
    ], [COL_W*0.36, COL_W*0.21, COL_W*0.14, COL_W*0.15, COL_W*0.14]),
    Spacer(1, 3),

    Paragraph("Table 2: PCA Dimensionality Study (SVM-RBF, C=50.0)", tbl_st),
    make_table([
        ["k", "Var Explained", "Test Acc", "Macro-F1", "% of Best"],
        ["2", "81.89%", "0.8781", "0.8763", "93.56%"],
        ["4", "95.09%", "0.8981", "0.9018", "96.28%"],
        ["8", "99.93%", "0.9265", "0.9366", "100.00%"],
        ["16", "100.00%", "0.9265", "0.9366", "100.00%"],
    ], [COL_W*0.12, COL_W*0.24, COL_W*0.21, COL_W*0.21, COL_W*0.22]),
    Spacer(1, 3),

    Image(os.path.join(FIG_DIR, "fig2_cm_and_pca_a3.png"), width=COL_W, height=COL_W*0.42),
    Paragraph("Fig. 2: 7x7 Test Confusion Matrix and Macro-F1 vs. PCA components k.", cap_st),

    Paragraph(
        "<b>Confused varieties:</b> SIRA (F1=0.8763) and DERMASON (F1=0.9229) exhibit the highest mutual confusion "
        "due to overlapping size/perimeter distributions, whereas BOMBAY (F1=1.0000) is completely separable. "
        "<b>Class weighting:</b> class_weight='balanced' slightly reduces both Accuracy (0.9265 to 0.9236 for SVM) and "
        "Macro-F1 (0.9366 to 0.9353) because BOMBAY is already 100% separated while up-weighting smaller classes adds "
        "boundary errors with DERMASON/SIRA. <b>PCA components:</b> k = 8 components capture 99.93% of variance and "
        "preserve 100% of full-feature Macro-F1 (exceeding the 98% threshold).", body_st),

    Paragraph("7. Conclusion", h1_st),
    Paragraph(
        "SVM-RBF (C=50.0, cw=None) achieves 0.9366 Macro-F1 on Dry Bean classification, and 8 PCA components suffice "
        "to match full-dimensional accuracy without loss.", body_st),

    Paragraph("AI Use Disclosure", h1_st),
    Paragraph(
        "I used an AI coding assistant (Google Antigravity) for boilerplate scikit-learn pipeline code, matplotlib "
        "figure styling, and report formatting. All code and report sections were verified by executing A3_notebook.ipynb "
        "top-to-bottom and checking every metric against executed outputs.", body_st),

    Paragraph("References", h1_st),
    Paragraph(
        "[1] M. Koklu and I. A. Ozkan, \"Multiclass classification of dry beans using computer vision and machine "
        "learning techniques,\" <i>Comput. Electron. Agric.</i>, vol. 174, 105507, 2020.", body_st),
]

doc.build(story)
print("Generated:", OUT_PDF)
