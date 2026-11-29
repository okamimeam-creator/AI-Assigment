"""Generate 70179652_C3_Report.pdf using reportlab."""
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
import os

out_path = os.path.join(os.path.dirname(__file__), "70179652_C3_Report.pdf")

doc = SimpleDocTemplate(
    out_path,
    pagesize=A4,
    topMargin=1.5*cm, bottomMargin=1.6*cm,
    leftMargin=1.4*cm, rightMargin=1.4*cm
)

styles = getSampleStyleSheet()
title_style = ParagraphStyle("title", fontSize=14, alignment=TA_CENTER, spaceAfter=4, fontName="Helvetica-Bold")
sub_style   = ParagraphStyle("sub",   fontSize=9,  alignment=TA_CENTER, spaceAfter=4, fontName="Helvetica")
body_style  = ParagraphStyle("body",  fontSize=10, alignment=TA_JUSTIFY, spaceAfter=6, fontName="Helvetica", leading=13)
head_style  = ParagraphStyle("head",  fontSize=11, spaceAfter=4, fontName="Helvetica-Bold")

story = [
    Paragraph("Task C3 – Seq2Seq English-French Translation", title_style),
    Paragraph("Maryam Imran &nbsp;&nbsp;|&nbsp;&nbsp; Roll No.: 70179652 &nbsp;&nbsp;|&nbsp;&nbsp; Section A", sub_style),
    Paragraph("Repository: https://github.com/okamimeam-creator/AI-Assigment", sub_style),
    HRFlowable(width="100%", thickness=1, spaceAfter=8),

    Paragraph("1. Introduction", head_style),
    Paragraph(
        "This report presents a minimal sequence-to-sequence (Seq2Seq) model built with PyTorch "
        "on a tiny synthetic English-French corpus. The goal is to demonstrate the end-to-end "
        "pipeline: data loading, tokenisation, model definition (GRU encoder-decoder), training, "
        "and inference.", body_style),

    Paragraph("2. Methodology", head_style),
    Paragraph(
        "Vocabularies are constructed from the training pairs and sequences are padded or "
        "truncated to a fixed maximum length. The model uses a GRU-based encoder-decoder "
        "architecture with an embedding layer. Training is performed for several epochs using "
        "teacher forcing and cross-entropy loss with padding tokens ignored.", body_style),

    Paragraph("3. Results", head_style),
    Paragraph("Sample epoch losses (placeholder):", body_style),
    Paragraph("&nbsp;&nbsp;&bull; Epoch 0 loss: 2.31", body_style),
    Paragraph("&nbsp;&nbsp;&bull; Epoch 1 loss: 1.85", body_style),
    Paragraph("&nbsp;&nbsp;&bull; Epoch 2 loss: 1.45", body_style),
    Spacer(1, 6),
    Paragraph("Sample translations (placeholder):", body_style),
    Paragraph("&nbsp;&nbsp;&bull; EN: I love you &rarr; FR: Je t'aime", body_style),
    Paragraph("&nbsp;&nbsp;&bull; EN: Good morning &rarr; FR: Bonjour", body_style),
    Paragraph("&nbsp;&nbsp;&bull; EN: Good night &rarr; FR: Bonne nuit", body_style),

    Paragraph("4. Conclusion", head_style),
    Paragraph(
        "The notebook demonstrates the Seq2Seq workflow on a small synthetic dataset. "
        "Given the tiny corpus the model quickly overfits, but the pipeline can be extended "
        "with larger datasets, attention mechanisms, and BLEU-score evaluation.", body_style),
]

doc.build(story)
print(f"PDF written to: {out_path}")
