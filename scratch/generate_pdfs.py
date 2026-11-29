import os
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

roll = '70179652'

# Root of the assignment folder
root_dir = os.path.abspath('..')

# Ensure report directories exist
a1_report_dir = os.path.join(root_dir, 'A1_Breast_Cancer_Diagnosis', 'report')
b1_report_dir = os.path.join(root_dir, 'B1_Fake_Job_Postings', 'report')

os.makedirs(a1_report_dir, exist_ok=True)
os.makedirs(b1_report_dir, exist_ok=True)

output_a1 = os.path.join(a1_report_dir, f"{roll}_A1_Report.pdf")
output_b1 = os.path.join(b1_report_dir, f"{roll}_B1_Report.pdf")

for out_path, title in [(output_a1, 'A1 – Breast Cancer Diagnosis'), (output_b1, 'B1 – Fake Job Postings')]:
    c = canvas.Canvas(out_path, pagesize=letter)
    width, height = letter
    c.setFont('Helvetica-Bold', 16)
    c.drawCentredString(width/2, height - 72, title)
    c.setFont('Helvetica', 12)
    c.drawString(72, height - 100, f'Student: Maryam Imran')
    c.drawString(72, height - 115, f'Roll No.: {roll}')
    c.drawString(72, height - 130, f'Section: A')
    c.showPage()
    c.save()

print('PDFs generated')
