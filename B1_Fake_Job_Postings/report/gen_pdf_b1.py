"""Generate 70179652_B1_Report.pdf using ReportLab (2-page A4 double-column)."""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, FrameBreak, Image)
from reportlab.platypus.frames import Frame
from reportlab.platypus.doctemplate import PageTemplate, BaseDocTemplate
from reportlab.lib import colors

OUT = os.path.join(os.path.dirname(__file__), "70179652_B1_Report.pdf")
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

class TwoColDoc(BaseDocTemplate):
    def __init__(self, fn):
        super().__init__(fn, pagesize=A4, leftMargin=ML, rightMargin=MR,
                         topMargin=MT, bottomMargin=MB)
        frames = []
        for i in range(2):
            x = ML + i*(COL_W + COL_GAP)
            frames.append(Frame(x, MB, COL_W, H - MT - MB, leftPadding=0, rightPadding=0,
                                bottomPadding=0, topPadding=0, id=f'col{i}'))
        self.addPageTemplates([PageTemplate(id='TwoCol', frames=frames)])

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

    # Header
    story.append(Paragraph("The University of Lahore \u2022 Department of Intelligent Systems \u2022 AI-101 Introduction to Artificial Intelligence", HDR_S))
    story.append(Spacer(1, 2))
    story.append(Paragraph("Task B1: Detecting Fraudulent Job Postings from Mixed Tabular and Text Data", TITLE_S))
    story.append(Paragraph("Maryam Imran \u2003|\u2003 Roll No. 70179652 \u2003|\u2003 Section A", sty('auth', fontSize=9, alignment=TA_CENTER, spaceAfter=2)))
    story.append(Paragraph("Repository: github.com/okamimeam-creator/AI-Assigment \u2003|\u2003 Instructor: Dr. Muhammad Awais, AI Architect",
                            sty('repo', fontSize=7, alignment=TA_CENTER, spaceAfter=4, textColor=colors.HexColor('#555555'))))
    story.append(Spacer(1, 3))

    # 1. Introduction
    story.append(Paragraph("1. Introduction", SEC_S))
    story.append(Paragraph(
        "Online recruitment scams expose job seekers to identity theft and financial fraud, yet fewer than 5% of "
        "listings are fraudulent. Effective screening requires fusing structured metadata with free-text descriptions "
        "without leaking test-set statistics. We trained Logistic Regression, calibrated Linear SVM, and Random Forest "
        "on the EMSCAD dataset. Main finding: calibrated Linear SVM combining structured features with TF-IDF "
        "uni/bi-grams achieves test-set fraud F1=0.8492 and PR-AUC=0.9376 (ROC-AUC=0.9914), outperforming "
        "text-only (PR-AUC=0.9144) and structured-only (PR-AUC=0.4045) ablations.", BODY_S))

    # 2. Problem Statement
    story.append(Paragraph("2. Problem Statement", SEC_S))
    story.append(Paragraph(
        "Given mixed-modality job posting x=(x_struct, x_text), learn f:x\u2192y\u2208{0,1} where y=1 is fraudulent. "
        "Under severe class imbalance (4.84% fraud), accuracy is uninformative; success is measured by fraud F1 and "
        "PR-AUC, alongside ROC-AUC.", BODY_S))

    # 3. Dataset
    story.append(Paragraph("3. Dataset Used", SEC_S))
    story.append(Paragraph(
        "Employment Scam Aegean Dataset (EMSCAD), Kaggle shivamb/real-or-fake-fake-jobposting-prediction (CC0). "
        "17,880 postings, 18 columns (job_id dropped). Text fields (title, company_profile, description, "
        "requirements, benefits) concatenated and lowercased after stripping URLs and placeholder tokens. "
        "Missing values retained as explicit miss_* binary indicators across 11 sparse columns.", BODY_S))

    # 4. Dataset Statistics
    story.append(Paragraph("4. Dataset Statistics", SEC_S))
    story.append(Paragraph(
        "Top missingness: salary_range (83.96%), department (64.58%), required_education (45.33%). "
        "Listings without company logo show 15.93% fraud rate vs 1.99% with logo. Fraudulent ads are shorter "
        "(mean 293.4 vs 395.9 words). Figure 1 shows class imbalance, missingness, and text-length distributions.", BODY_S))

    story.append(Paragraph("Table 1: EMSCAD dataset statistics (N=17,880).", CAPTION_S))
    t1_data = [
        [Paragraph('Property', TBL_H), Paragraph('Value', TBL_H)],
        [Paragraph('Samples', TBL_B), Paragraph('17,880 (17,014 real / 866 fraud, 4.84%)', TBL_BC)],
        [Paragraph('Features', TBL_B), Paragraph('3 num / 14 bin+miss / 6 cat / 5 text (20k TF-IDF)', TBL_BC)],
        [Paragraph('Mean text length', TBL_B), Paragraph('Real: 395.9 words / Fraud: 293.4 words', TBL_BC)],
        [Paragraph('Top missingness', TBL_B), Paragraph('salary_range 83.96%, dept 64.58%', TBL_BC)],
        [Paragraph('Train / Val / Test', TBL_B), Paragraph('10,728 / 4,470 / 2,682', TBL_BC)],
    ]
    t1 = Table(t1_data, colWidths=[COL_W*0.42, COL_W*0.58])
    t1.setStyle(tbl_style())
    story.append(t1)
    story.append(Spacer(1, 4))

    story.extend(fig("fig1_eda_b1.png", COL_W,
                     "Fig. 1: Class imbalance, missingness heatmap, and fraud rate by employment type."))

    # 5. Methods
    story.append(Paragraph("5. Methods", SEC_S))
    story.append(Paragraph(
        "60/25/15 stratified train/val/test split (seed=42). Single ColumnTransformer pipeline: "
        "StandardScaler for numeric; OneHotEncoder (handle_unknown='ignore') for categorical; "
        "TfidfVectorizer(max_features=20000, ngram_range=(1,2), sublinear_tf=True) for concatenated text; "
        "miss_* indicators passed through. Models: Logistic Regression (class_weight='balanced', C=0.1, "
        "solver='lbfgs'); Linear SVM with CalibratedClassifierCV (C=0.5); Random Forest (100 trees, "
        "class_weight='balanced_subsample'). Threshold t* tuned on validation set to maximise fraud F1.", BODY_S))

    story.append(FrameBreak())  # column 2

    # 6. Results
    story.append(Paragraph("6. Results", SEC_S))

    story.append(Paragraph("Table 2: Test-set results (combined features, N=2,682).", CAPTION_S))
    t2_data = [
        [Paragraph(h, TBL_H) for h in ['Model', 'Prec', 'Rec', 'F1', 'PR-AUC', 'ROC-AUC']],
        [Paragraph('Log. Reg.', TBL_B), Paragraph('0.8947', TBL_BC), Paragraph('0.7846', TBL_BC),
         Paragraph('0.8361', TBL_BC), Paragraph('0.9219', TBL_BC), Paragraph('0.9915', TBL_BC)],
        [Paragraph('Linear SVM', TBL_B), Paragraph('0.8770', TBL_BC), Paragraph('0.8231', TBL_BC),
         Paragraph('0.8492', TBL_BC), Paragraph('0.9376', TBL_BC), Paragraph('0.9914', TBL_BC)],
        [Paragraph('Rand. Forest', TBL_B), Paragraph('0.8632', TBL_BC), Paragraph('0.6308', TBL_BC),
         Paragraph('0.7289', TBL_BC), Paragraph('0.8252', TBL_BC), Paragraph('0.9813', TBL_BC)],
    ]
    cws2 = [COL_W*0.26, COL_W*0.14, COL_W*0.14, COL_W*0.14, COL_W*0.17, COL_W*0.15]
    t2 = Table(t2_data, colWidths=cws2)
    t2.setStyle(tbl_style())
    story.append(t2)
    story.append(Spacer(1, 3))

    story.append(Paragraph("Table 3: Ablation study on test set (Linear SVM).", CAPTION_S))
    t3_data = [
        [Paragraph(h, TBL_H) for h in ['Feature Set', 't*', 'Prec/Rec', 'F1', 'PR-AUC']],
        [Paragraph('Structured Only', TBL_B), Paragraph('0.160', TBL_BC), Paragraph('0.386/0.639', TBL_BC),
         Paragraph('0.481', TBL_BC), Paragraph('0.405', TBL_BC)],
        [Paragraph('Text Only', TBL_B), Paragraph('0.485', TBL_BC), Paragraph('0.943/0.762', TBL_BC),
         Paragraph('0.843', TBL_BC), Paragraph('0.914', TBL_BC)],
        [Paragraph('Combined', TBL_B), Paragraph('0.400', TBL_BC), Paragraph('0.877/0.823', TBL_BC),
         Paragraph('0.849', TBL_BC), Paragraph('0.938', TBL_BC)],
    ]
    cws3 = [COL_W*0.33, COL_W*0.12, COL_W*0.22, COL_W*0.17, COL_W*0.16]
    t3 = Table(t3_data, colWidths=cws3)
    t3.setStyle(tbl_style())
    story.append(t3)
    story.append(Spacer(1, 3))

    story.extend(fig("fig2_pr_and_cm_b1.png", COL_W,
                     "Fig. 2: Precision-Recall curves and confusion matrix for Linear SVM (t*=0.400)."))

    # 7. Analysis
    story.append(Paragraph("7. Analysis", SEC_S))
    story.append(Paragraph("Why accuracy is misleading:", SSEC_S))
    story.append(Paragraph(
        "95.16% of postings are legitimate, so a trivial model achieves 95.16% accuracy while catching 0% of scams. "
        "Random Forest reaches 97.73% accuracy yet misses 48/130 (36.9%) fraudulent postings.", BODY_S))
    story.append(Paragraph("Ablation gains:", SSEC_S))
    story.append(Paragraph(
        "Combined over Structured Only: +0.368 F1, +0.533 PR-AUC. Combined over Text Only: +0.023 PR-AUC, "
        "recovering 8 additional scams (Recall 0.762\u21920.823).", BODY_S))
    story.append(Paragraph("Predictive features:", SSEC_S))
    story.append(Paragraph(
        "Top fraud n-grams: 'link', 'earn', 'money', 'data entry'. Top structured fraud signals: "
        "industry=Oil & Energy, miss_company_profile (+1.438). True negatives: "
        "function=Health Care Provider, industry=Internet. The 15 LR false positives include legitimate "
        "hourly/clerical listings with no company branding.", BODY_S))

    story.extend(fig("fig3_ablation_and_top_features_b1.png", COL_W,
                     "Fig. 3: Top-20 LR coefficients for fraud/real classes (TF-IDF + structured features)."))

    # 8. Conclusion
    story.append(Paragraph("8. Conclusion", SEC_S))
    story.append(Paragraph(
        "Calibrated Linear SVM combining TF-IDF and structured metadata achieved fraud F1=0.8492 and "
        "PR-AUC=0.9376, outperforming both single-modality ablations. Random Forest struggles on 20k-dimensional "
        "sparse TF-IDF. Future work: LightGBM over SVD-compressed text or sentence embeddings (all-MiniLM-L6-v2).", BODY_S))

    # AI Disclosure
    story.append(Paragraph("AI Use Disclosure", sty('disc_h', fontSize=9, fontName='Helvetica-Bold', spaceBefore=4, spaceAfter=2)))
    story.append(Paragraph(
        "An AI assistant (Google Antigravity / Gemini) was used for ColumnTransformer boilerplate, matplotlib "
        "syntax, and LaTeX formatting. All code was verified by executing the full notebook on the 17,880-row "
        "EMSCAD dataset. All experiments and analysis are my own responsibility.", DISC_S))

    # References
    story.append(Paragraph("References", SEC_S))
    story.append(Paragraph("[1] S. Vidros et al., 'Automatic detection of online recruitment frauds,' "
                            "Future Internet, vol. 9, no. 1, 2017.", BIBLIO_S))
    story.append(Paragraph("[2] F. Pedregosa et al., 'Scikit-learn,' JMLR, vol. 12, pp. 2825\u20132830, 2011.", BIBLIO_S))

    doc.build(story)
    print(f"PDF written to {OUT}")

if __name__ == "__main__":
    build()
