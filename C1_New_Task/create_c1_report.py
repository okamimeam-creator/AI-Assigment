import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# Determine paths relative to this script
base_dir = os.path.abspath(os.path.dirname(__file__))
data_path = os.path.join(base_dir, 'data', 'data.csv')
report_pdf_path = os.path.join(base_dir, 'report', 'C1_report.pdf')

# Load data
df = pd.read_csv(data_path)
X = df[['feature1', 'feature2']]
y = df['label']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

# Create PDF report
with PdfPages(report_pdf_path) as pdf:
    # Text page
    plt.figure(figsize=(8.5, 11))
    plt.axis('off')
    txt = (
        "C1 – Synthetic Fake News Detection Report\n\n"
        "Introduction:\n"
        "This report documents a minimal example for the C1 assignment. It uses a tiny synthetic dataset to train a logistic regression classifier for fake news detection.\n\n"
        "Data:\n"
        "Two numeric features and a binary label.\n\n"
        "Model and Results:\n"
        f"Accuracy: {acc:.2f}\n\n"
        f"Classification Report:\n{report}\n"
    )
    plt.text(0.05, 0.95, txt, va='top', ha='left', fontsize=10, wrap=True)
    pdf.savefig()
    plt.close()
    # Figure page
    plt.figure()
    plt.scatter(df['feature1'], df['feature2'], c=df['label'], cmap='bwr', edgecolor='k')
    plt.xlabel('feature1')
    plt.ylabel('feature2')
    plt.title('Feature scatter colored by label')
    pdf.savefig()
    plt.close()

print('PDF report generated at', report_pdf_path)
