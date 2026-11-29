"""Generate 70179652_B2_Report.pdf in A4 two-column IEEE-like layout using reportlab."""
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
OUT_PDF = os.path.join(BASE_DIR, "70179652_B2_Report.pdf")

W, H = A4
MARGIN_L, MARGIN_R, MARGIN_T, MARGIN_B = 1.3 * cm, 1.3 * cm, 1.3 * cm, 1.3 * cm
GAP = 0.55 * cm
COL_W = (W - MARGIN_L - MARGIN_R - GAP) / 2.0
HEADER_H = 1.9 * cm

def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.grey)
    canvas.drawRightString(W - MARGIN_R, 0.8 * cm, f"AI-101 ML Assignment | Task B2 | Page {doc.page}")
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

title_st = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=12.0, leading=14.0, alignment=TA_CENTER, spaceAfter=3)
sub_st   = ParagraphStyle("sub",   fontName="Helvetica", fontSize=8.5, leading=10.5, alignment=TA_CENTER, spaceAfter=2)
h1_st    = ParagraphStyle("h1",    fontName="Helvetica-Bold", fontSize=9.5, leading=11.5, spaceBefore=5, spaceAfter=2)
h2_st    = ParagraphStyle("h2",    fontName="Helvetica-Bold", fontSize=8.8, leading=10.5, spaceBefore=3, spaceAfter=1.5)
body_st  = ParagraphStyle("body",  fontName="Helvetica", fontSize=8.2, leading=10.0, alignment=TA_JUSTIFY, spaceAfter=3)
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
    Paragraph("Task B2 — Predicting Wine Critic Scores from Tasting Notes and Metadata", title_st),
    Paragraph("Maryam Imran &nbsp;|&nbsp; Roll No.: 70179652 &nbsp;|&nbsp; Section: A", sub_st),
    Paragraph("Repository: https://github.com/okamimeam-creator/AI-Assigment", sub_st),
    FrameBreak(),
    NextPageTemplate("LaterPages"),

    Paragraph("1. Introduction", h1_st),
    Paragraph(
        "Wine critic scores quantify perceived quality from both structured attributes (price, origin, grape variety) "
        "and unstructured sensory descriptions. Using 119,988 unique WineEnthusiast reviews, we compare metadata-only, "
        "text-only, and combined regression models. Combining TF-IDF tasting notes with structured metadata via Ridge "
        "regression (alpha=1.0) achieves the best test performance (MAE=1.1471, RMSE=1.4643, R<sup>2</sup>=0.7758), "
        "outperforming metadata-only (R<sup>2</sup>=0.4393) and text-only (R<sup>2</sup>=0.7161) ablations.", body_st),

    Paragraph("2. Problem Statement", h1_st),
    Paragraph(
        "Given numeric log(price), categorical metadata (country, province, variety, winery, taster_name), and "
        "free-text description, the task is supervised regression to predict critic points in [80, 100]. Performance is "
        "evaluated by MAE, RMSE, and R<sup>2</sup>. Exact duplicate reviews must be removed before splitting to prevent leakage.", body_st),

    Paragraph("3. Dataset Used", h1_st),
    Paragraph(
        "We use Wine Reviews (winemag-data-130k-v2.csv, 129,971 raw rows) [1]. Removing exact duplicates on "
        "(description, title) eliminates 9,983 rows (7.68%), leaving 119,988 unique reviews. Missing values occur "
        "mainly in taster_name (24,917) and price (8,395).", body_st),

    Paragraph("4. Dataset Statistics", h1_st),
    Paragraph(
        "Points span 80–100 (mean=88.44, std=3.09). Median price is $25.00 (max $3,300.00), and log(price) correlates "
        "strongly with points (r=0.6177), as does description word count (r=0.5218). Fig. 1 summarises score/price "
        "distributions, top-10 countries, and word-count vs. points.", body_st),
    Image(os.path.join(FIG_DIR, "fig1_eda_b2.png"), width=COL_W, height=COL_W*0.69),
    Paragraph("Fig. 1: EDA — points, log(price), top-10 countries, and word count vs. points.", cap_st),

    Paragraph("5. Methodology", h1_st),
    Paragraph("5.1 Learning Setting", h2_st),
    Paragraph(
        "We compare a Mean Baseline (DummyRegressor), Ridge Regression, SGDRegressor, and HistGradientBoostingRegressor "
        "(on SVD-compressed TF-IDF + metadata), alongside metadata-only, text-only, and combined ablations.", body_st),
    Paragraph("5.2 Data Split Approach", h2_st),
    Paragraph(
        "Post de-duplication, an 80/10/10 split (seed=42) yields 95,990 train, 11,999 validation, and 11,999 test "
        "reviews. ColumnTransformer fits strictly on training data: log(price) with median imputation + missing indicator "
        "+ StandardScaler; OneHotEncoder(max_categories=40); TfidfVectorizer(20k, 1-2 grams, sublinear_tf).", body_st),
    Paragraph("5.3 Parameter Settings", h2_st),
    Paragraph(
        "Validation RMSE tuned Ridge alpha in {1.0, 3.0, 10.0} (best alpha=1.0, Val RMSE=1.4781). SGDRegressor used "
        "alpha=1e-5; HistGradientBoosting used TruncatedSVD(30), max_iter=100, max_depth=8, lr=0.1.", body_st),

    Paragraph("6. Results and Analysis", h1_st),
    Paragraph("Table 1: Test-Set Metrics and Ablation (N = 11,999)", tbl_st),
    make_table([
        ["Mode", "Model", "MAE", "RMSE", "R2"],
        ["Baseline", "Mean Baseline", "2.5290", "3.0923", "0.0000"],
        ["Metadata", "Ridge (alpha=1.0)", "1.8305", "2.3156", "0.4393"],
        ["Metadata", "SGDRegressor", "2.0575", "2.7268", "0.2224"],
        ["Text", "Ridge (alpha=1.0)", "1.3009", "1.6475", "0.7161"],
        ["Combined*", "Ridge (alpha=1.0)", "1.1471", "1.4643", "0.7758"],
        ["Combined", "SGDRegressor", "1.6840", "2.2611", "0.4653"],
        ["Combined", "HistGradBoost", "1.4794", "1.8879", "0.6273"],
    ], [COL_W*0.18, COL_W*0.36, COL_W*0.15, COL_W*0.16, COL_W*0.15]),
    Spacer(1, 3),

    Paragraph("Table 2: Test MAE per Points Band (Ridge Combined)", tbl_st),
    make_table([
        ["Band", "Count", "Mean MAE", "Std"],
        ["80-84", "1,216", "1.5061", "1.1387"],
        ["85-89", "6,248", "1.0178", "0.7836"],
        ["90-94", "4,299", "1.1946", "0.9190"],
        ["95-100", "236", "1.8564", "1.4687"],
    ], [COL_W*0.25, COL_W*0.25, COL_W*0.25, COL_W*0.25]),
    Spacer(1, 3),

    Image(os.path.join(FIG_DIR, "fig2_residuals_and_bands_b2.png"), width=COL_W, height=COL_W*0.39),
    Paragraph("Fig. 2: Residuals vs. predicted and MAE by points band.", cap_st),
    Image(os.path.join(FIG_DIR, "fig3_ablation_and_words_b2.png"), width=COL_W, height=COL_W*0.39),
    Paragraph("Fig. 3: Ridge modality ablation and top positive/negative TF-IDF words.", cap_st),

    Paragraph(
        "<b>Text beyond price/origin:</b> Adding tasting notes boosts R<sup>2</sup> from 0.4393 to 0.7758 and cuts MAE "
        "from 1.83 to 1.15 points. <b>Word coefficients:</b> Positive drivers include <i>gorgeous</i> (+8.63), "
        "<i>superb</i> (+8.06), <i>delicious</i> (+7.36), and <i>complex</i> (+7.09); negative drivers include "
        "<i>lacks</i> (-5.95), <i>weird</i> (-5.62), <i>odd</i> (-5.17), and <i>sour</i> (-5.14). "
        "<b>Extremes &amp; regression to the mean:</b> Bands 80–84 (MAE=1.51) and 95–100 (MAE=1.86) have higher error "
        "than 85–89 (1.02) because L2-regularised MSE predictions shrink toward the mean (88.44). "
        "<b>De-duplication:</b> Leaving the 9,983 duplicates in would leak identical reviews across splits and artificially "
        "inflate test R<sup>2</sup>.", body_st),

    Paragraph("7. Conclusion", h1_st),
    Paragraph(
        "Combining TF-IDF tasting notes with log(price) and origin metadata via Ridge (alpha=1.0) predicts critic "
        "scores within 1.15 MAE (R<sup>2</sup>=0.7758).", body_st),

    Paragraph("AI Use Disclosure", h1_st),
    Paragraph(
        "I used an AI coding assistant (Google Antigravity) for boilerplate ColumnTransformer code, plotting, and report "
        "formatting. All results were verified by executing B2_notebook.ipynb top-to-bottom.", body_st),

    Paragraph("References", h1_st),
    Paragraph(
        "[1] WineEnthusiast / Zackthoutt, \"Wine Reviews Dataset (winemag-data-130k-v2.csv),\" Kaggle / TidyTuesday, 2017.", body_st),
]

doc.build(story)
print("Generated:", OUT_PDF)
