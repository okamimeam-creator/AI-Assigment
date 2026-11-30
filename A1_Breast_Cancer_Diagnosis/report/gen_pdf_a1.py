"""Generate 70179652_A1_Report.pdf using ReportLab (2-page A4 double-column)."""
import os, textwrap
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, FrameBreak, NextPageTemplate,
                                 PageBreak, Image, KeepTogether)
from reportlab.platypus.frames import Frame
from reportlab.platypus.doctemplate import PageTemplate, BaseDocTemplate
from reportlab.lib import colors
from reportlab.lib.units import mm

OUT = os.path.join(os.path.dirname(__file__), "70179652_A1_Report.pdf")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")

W, H = A4
ML, MR, MT, MB = 1.4*cm, 1.4*cm, 1.5*cm, 1.6*cm
COL_GAP = 0.6*cm
COL_W = (W - ML - MR - COL_GAP) / 2

styles = getSampleStyleSheet()
def sty(name, parent='Normal', **kw):
    return ParagraphStyle(name, parent=styles[parent], **kw)

TITLE_S  = sty('Title2', fontSize=13, leading=16, alignment=TA_CENTER, spaceAfter=3)
HDR_S    = sty('Hdr',    fontSize=7,  leading=9,  alignment=TA_CENTER, spaceAfter=1, textColor=colors.HexColor('#444444'))
SEC_S    = sty('Sec',    fontSize=10, leading=12, spaceBefore=6, spaceAfter=2, fontName='Helvetica-Bold')
SSEC_S   = sty('SSec',  fontSize=9,  leading=11, spaceBefore=4, spaceAfter=1, fontName='Helvetica-Bold')
BODY_S   = sty('Body',  fontSize=8.5,leading=11, alignment=TA_JUSTIFY, spaceAfter=3)
CAPTION_S= sty('Cap',   fontSize=7.5,leading=9,  alignment=TA_CENTER, spaceAfter=4, fontName='Helvetica-Oblique')
TBL_H    = sty('TH',    fontSize=7,  leading=8,  fontName='Helvetica-Bold', alignment=TA_CENTER)
TBL_B    = sty('TB',    fontSize=7,  leading=8,  alignment=TA_LEFT)
TBL_BC   = sty('TBC',   fontSize=7,  leading=8,  alignment=TA_CENTER)
BIBLIO_S = sty('Bib',   fontSize=7,  leading=9,  spaceAfter=2)
DISC_S   = sty('Disc',  fontSize=8,  leading=10, alignment=TA_JUSTIFY, spaceAfter=3, fontName='Helvetica-Oblique')

def make_frames(doc, two_col=True):
    frames = []
    if two_col:
        for i in range(2):
            x = ML + i*(COL_W + COL_GAP)
            frames.append(Frame(x, MB, COL_W, H - MT - MB, leftPadding=0, rightPadding=0,
                                bottomPadding=0, topPadding=0, id=f'col{i}'))
    else:
        frames.append(Frame(ML, MB, W-ML-MR, H-MT-MB, leftPadding=0, rightPadding=0,
                            bottomPadding=0, topPadding=0, id='single'))
    return frames

class TwoColDoc(BaseDocTemplate):
    def __init__(self, fn):
        super().__init__(fn, pagesize=A4, leftMargin=ML, rightMargin=MR,
                         topMargin=MT, bottomMargin=MB)
        self.addPageTemplates([
            PageTemplate(id='TwoCol', frames=make_frames(self, True)),
        ])

def fig(name, width=COL_W, caption=None):
    path = os.path.join(FIG_DIR, name)
    elems = []
    if os.path.exists(path):
        elems.append(Image(path, width=width, height=width*0.68))
    if caption:
        elems.append(Paragraph(caption, CAPTION_S))
    return elems

def tbl_style(header_rows=1):
    return TableStyle([
        ('BACKGROUND', (0,0), (-1, header_rows-1), colors.HexColor('#DDDDDD')),
        ('FONTNAME',   (0,0), (-1, header_rows-1), 'Helvetica-Bold'),
        ('FONTSIZE',   (0,0), (-1,-1), 7),
        ('LEADING',    (0,0), (-1,-1), 8.5),
        ('GRID',       (0,0), (-1,-1), 0.3, colors.grey),
        ('ROWBACKGROUNDS', (0, header_rows), (-1,-1), [colors.white, colors.HexColor('#F5F5F5')]),
        ('ALIGN',      (1,0), (-1,-1), 'CENTER'),
        ('ALIGN',      (0,0), (0,-1), 'LEFT'),
        ('VALIGN',     (0,0), (-1,-1), 'MIDDLE'),
        ('LEFTPADDING',(0,0),(-1,-1), 2),
        ('RIGHTPADDING',(0,0),(-1,-1), 2),
        ('TOPPADDING', (0,0),(-1,-1), 1.5),
        ('BOTTOMPADDING',(0,0),(-1,-1), 1.5),
    ])

def build():
    doc = TwoColDoc(OUT)
    story = []

    # ---- HEADER (full-width before two-col; we'll use a single wide frame trick)
    hdr_text = ("The University of Lahore \u2022 Department of Intelligent Systems "
                "\u2022 AI-101 Introduction to Artificial Intelligence")
    story.append(Paragraph(hdr_text, HDR_S))
    story.append(Spacer(1, 2))
    story.append(Paragraph("Task A1: Breast Cancer Diagnosis from Cell-Nucleus Measurements", TITLE_S))
    story.append(Paragraph("Maryam Imran \u2003|\u2003 Roll No. 70179652 \u2003|\u2003 Section A", sty('auth', fontSize=9, alignment=TA_CENTER, spaceAfter=2)))
    story.append(Paragraph("Repository: github.com/okamimeam-creator/AI-Assigment \u2003|\u2003 Instructor: Dr. Muhammad Awais, AI Architect",
                            sty('repo', fontSize=7, alignment=TA_CENTER, spaceAfter=4, textColor=colors.HexColor('#555555'))))
    story.append(Spacer(1, 3))

    # ---- SECTION 1: Introduction
    story.append(Paragraph("1. Introduction", SEC_S))
    story.append(Paragraph(
        "Early and reliable distinction between malignant and benign breast tumours from fine-needle aspirate (FNA) "
        "cytology is critical in clinical screening. We benchmarked four classifiers\u2014Logistic Regression, "
        "RBF-kernel SVM, Random Forest, and Gradient Boosting\u2014on the Breast Cancer Wisconsin (Diagnostic) dataset "
        "using leakage-free pipelines and 5-fold stratified cross-validation. Our main finding is that balanced "
        "Logistic Regression achieves a test-set F1 of 0.9880 (97.62% malignant recall, 0.9977 ROC-AUC), "
        "outperforming tree ensembles, while threshold tuning on SVM (RBF) lifts recall from 0.9286 to 0.9762 "
        "at zero precision cost.", BODY_S))

    # ---- SECTION 2: Problem Statement
    story.append(Paragraph("2. Problem Statement", SEC_S))
    story.append(Paragraph(
        "Given x \u2208 \u211d\u00b3\u2070 of real-valued cell-nucleus morphological measurements, learn binary "
        "classifier f : x \u2192 y \u2208 {0,1} where y=1 is malignant. Because false negatives are clinically "
        "far costlier, success is measured by malignant recall, F1-score, and ROC-AUC under moderate class imbalance "
        "(37.26% malignant).", BODY_S))

    # ---- SECTION 3: Dataset
    story.append(Paragraph("3. Dataset", SEC_S))
    story.append(Paragraph(
        "Breast Cancer Wisconsin (Diagnostic) dataset (UCI ML Repository ID 17; CC BY 4.0), loaded via "
        "sklearn.datasets.load_breast_cancer(). Contains 569 samples, 30 features (mean/SE/worst of 10 nucleus "
        "properties), zero missing values, zero duplicates. Target remapped so malignant=1 (positive class).", BODY_S))

    # ---- Table 1
    story.append(Paragraph("Table 1: Dataset statistics.", CAPTION_S))
    t1_data = [
        [Paragraph('Property', TBL_H), Paragraph('Value', TBL_H)],
        [Paragraph('Samples (after cleaning)', TBL_B), Paragraph('569 (0 removed, 0 duplicates)', TBL_BC)],
        [Paragraph('Features (numeric/cat/text)', TBL_B), Paragraph('30 / 0 / 0', TBL_BC)],
        [Paragraph('Target classes', TBL_B), Paragraph('Benign: 357 (62.74%), Malignant: 212 (37.26%)', TBL_BC)],
        [Paragraph('Missing values (%)', TBL_B), Paragraph('0%', TBL_BC)],
        [Paragraph('Train / Test', TBL_B), Paragraph('455 (5-fold CV) / 114', TBL_BC)],
    ]
    t1 = Table(t1_data, colWidths=[COL_W*0.5, COL_W*0.5])
    t1.setStyle(tbl_style())
    story.append(t1)
    story.append(Spacer(1, 4))

    # ---- SECTION 4: Dataset Statistics
    story.append(Paragraph("4. Dataset Statistics", SEC_S))
    story.append(Paragraph(
        "Strong multicollinearity: 21 feature pairs exceed |r| \u2265 0.90, led by mean radius\u2013mean perimeter "
        "(r=0.9979). Figure 1 shows the class distribution, top-10 feature correlations, and class-conditional "
        "violin plots for the 5 most discriminative features.", BODY_S))

    # ---- Figure 1
    story.extend(fig("fig1_eda_class_and_correlation.png", COL_W,
                     "Fig. 1: EDA \u2014 class distribution, correlation heatmap, and class-conditional distributions."))

    # ---- SECTION 5: Methods
    story.append(Paragraph("5. Methods", SEC_S))
    story.append(Paragraph(
        "An 80/20 stratified train-test split (seed 42) followed by 5-fold stratified CV. Each pipeline: "
        "StandardScaler \u2192 classifier. Logistic Regression (class_weight='balanced', C=0.1, max_iter=1000); "
        "SVM-RBF (class_weight='balanced', C=50, \u03b3=0.001); Random Forest (200 trees, class_weight='balanced'); "
        "Gradient Boosting (100 trees, lr=0.1). Collinear features study: 10 features with |r|>0.90 "
        "(train-only) dropped, leaving 20. Threshold study: OOF search targeting \u2265 0.95 recall on SVM-RBF.", BODY_S))

    story.append(FrameBreak())  # move to column 2

    # ---- SECTION 6: Results
    story.append(Paragraph("6. Results", SEC_S))

    # ---- Table 2
    story.append(Paragraph("Table 2: Test-set results (all models, combined features).", CAPTION_S))
    t2_data = [
        [Paragraph(h, TBL_H) for h in ['Model', 'CV F1', 'Acc', 'Prec', 'Rec', 'F1 / AUC']],
        [Paragraph('Log. Reg.', TBL_B), Paragraph('0.9671\u00b10.0112', TBL_BC), Paragraph('0.9912', TBL_BC),
         Paragraph('1.0000', TBL_BC), Paragraph('0.9762', TBL_BC), Paragraph('0.9880 / 0.9977', TBL_BC)],
        [Paragraph('SVM (RBF)', TBL_B), Paragraph('0.9695\u00b10.0198', TBL_BC), Paragraph('0.9737', TBL_BC),
         Paragraph('1.0000', TBL_BC), Paragraph('0.9286', TBL_BC), Paragraph('0.9630 / 0.9960', TBL_BC)],
        [Paragraph('Rand. Forest', TBL_B), Paragraph('0.9553\u00b10.0284', TBL_BC), Paragraph('0.9737', TBL_BC),
         Paragraph('1.0000', TBL_BC), Paragraph('0.9286', TBL_BC), Paragraph('0.9630 / 0.9950', TBL_BC)],
        [Paragraph('Grad. Boost.', TBL_B), Paragraph('0.9645\u00b10.0118', TBL_BC), Paragraph('0.9649', TBL_BC),
         Paragraph('1.0000', TBL_BC), Paragraph('0.9048', TBL_BC), Paragraph('0.9500 / 0.9934', TBL_BC)],
    ]
    cws = [COL_W*0.22, COL_W*0.19, COL_W*0.12, COL_W*0.12, COL_W*0.12, COL_W*0.23]
    t2 = Table(t2_data, colWidths=cws)
    t2.setStyle(tbl_style())
    story.append(t2)
    story.append(Spacer(1, 4))

    story.extend(fig("fig2_roc_and_cm.png", COL_W,
                     "Fig. 2: ROC curves (all models) and confusion matrix for SVM-RBF at t=0.50."))

    # ---- SECTION 7: Analysis
    story.append(Paragraph("7. Analysis", SEC_S))
    story.append(Paragraph("Best Model:", SSEC_S))
    story.append(Paragraph(
        "Logistic Regression is best (F1=0.9880, AUC=0.9977, only 1 FN). Standardised features are nearly linearly "
        "separable; simpler L2-regularised model (C=0.1) avoids overfitting. Accuracy is misleading: a majority-class "
        "baseline achieves 62.74% while missing 100% of cancers.", BODY_S))
    story.append(Paragraph("Threshold Study:", SSEC_S))
    story.append(Paragraph(
        "For SVM-RBF, default t=0.50 gives Recall=0.9286 (3 FN, 0 FP). Lowering to t=0.30 raises recall to 0.9762 "
        "(1 FN, 0 FP) at zero precision cost. t=0.05 achieves 1.0000 recall but 17 FP (Prec=0.7119).", BODY_S))
    story.append(Paragraph("Feature Importance:", SSEC_S))
    story.append(Paragraph(
        "Top LR coefficients: worst texture (+0.6279), worst radius (+0.5066), radius error (+0.4795). "
        "RF ranks worst area (0.1529) and worst concave points (0.1345) highest. Dropping 10 collinear features "
        "improves SVM F1 (0.9630\u21920.9756) but slightly reduces LR and RF.", BODY_S))

    story.extend(fig("fig3_threshold_and_importance.png", COL_W,
                     "Fig. 3: LR coefficients, RF importances, and collinear feature ablation results."))

    # ---- SECTION 8: Conclusion
    story.append(Paragraph("8. Conclusion", SEC_S))
    story.append(Paragraph(
        "Regularised Logistic Regression provides the highest test-set F1 (0.9880) and ROC-AUC (0.9977). "
        "Lowering SVM-RBF threshold to 0.30 achieves \u226595% malignant recall without sacrificing precision. "
        "Collinear feature pruning simplifies the model to 20 inputs with minimal accuracy trade-off.", BODY_S))

    # ---- AI Disclosure
    story.append(Paragraph("AI Use Disclosure", sty('disc_h', fontSize=9, fontName='Helvetica-Bold', spaceBefore=4, spaceAfter=2)))
    story.append(Paragraph(
        "An AI assistant (Antigravity / Gemini) was used for boilerplate Python plotting code, structuring "
        "scikit-learn pipelines, and LaTeX formatting. All code was verified by executing the full notebook "
        "and checking every metric. All experiments and analysis are my own responsibility.", DISC_S))

    # ---- References
    story.append(Paragraph("References", SEC_S))
    story.append(Paragraph("[1] W. N. Street et al., 'Nuclear feature extraction for breast tumor diagnosis,' "
                            "IS&T/SPIE Symposium, 1993. UCI ML Repository ID 17.", BIBLIO_S))
    story.append(Paragraph("[2] F. Pedregosa et al., 'Scikit-learn: Machine learning in Python,' "
                            "JMLR, vol. 12, pp. 2825\u20132830, 2011.", BIBLIO_S))

    doc.build(story)
    print(f"PDF written to {OUT}")

if __name__ == "__main__":
    build()
