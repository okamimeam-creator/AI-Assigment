"""
build_b3_notebook.py
Create and execute B3_notebook.ipynb for Fake News Detection.
Run from the AI101-ML-Assignment root directory.
"""
import nbformat as nbf
import os, sys

TASK_DIR = os.path.join(os.path.dirname(__file__), "B3_Fake_News_Detection")
NB_PATH  = os.path.join(TASK_DIR, "B3_notebook.ipynb")

cells = []

def code(src): cells.append(nbf.v4.new_code_cell(src.strip()))
def md(src):   cells.append(nbf.v4.new_markdown_cell(src.strip()))

md("""# Task B3 — Fake News Detection from Article Text and Metadata
**Student:** Maryam Imran | **Roll No.:** 70179652 | **Section:** A  
**Course:** AI-101 Introduction to Artificial Intelligence — Fall 2026  
**Dataset:** Fake-or-Real News (Clément Bisaillon via GitHub mirror, ~20,800 articles)
""")

# Cell 1: Imports & seed
code("""
import os, warnings, urllib.request, random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import hstack

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             roc_auc_score, average_precision_score,
                             precision_score, recall_score, accuracy_score,
                             RocCurveDisplay, PrecisionRecallDisplay)

warnings.filterwarnings('ignore')
SEED = 42
random.seed(SEED); np.random.seed(SEED)
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs("data", exist_ok=True)
print("Imports OK | SEED =", SEED)
""")

# Cell 2: Download data
code("""
DATA_PATH = "data/fake_or_real_news.csv"
if not os.path.exists(DATA_PATH):
    url = ("https://raw.githubusercontent.com/lutzhamel/fake-news"
           "/master/data/fake_or_real_news.csv")
    print(f"Downloading from {url} ...")
    urllib.request.urlretrieve(url, DATA_PATH)
    print("Download complete.")
else:
    print("Data already present.")
df_raw = pd.read_csv(DATA_PATH)
print(df_raw.shape, df_raw.dtypes.to_dict())
print(df_raw.head(3))
""")

# Cell 3: EDA
code("""
# --- Basic cleaning ---
df = df_raw.copy()
# Drop index column if present
if 'Unnamed: 0' in df.columns:
    df.drop(columns=['Unnamed: 0'], inplace=True)

# Map label to binary
df['label_bin'] = (df['label'].str.upper() == 'FAKE').astype(int)
print("Class distribution:")
print(df['label_bin'].value_counts())
print(f"\\nFake rate: {df['label_bin'].mean():.4f}")

# Text length features
df['title_len'] = df['title'].fillna('').str.split().str.len()
df['text_len']  = df['text'].fillna('').str.split().str.len()
df['text'] = df['text'].fillna('')
df['title'] = df['title'].fillna('')
# Subject
print("\\nSubject counts:")
print(df['subject'].value_counts())
""")

# Cell 4: Figure 1 - EDA
code("""
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# Panel A: Class distribution
counts = df['label_bin'].value_counts().sort_index()
bars = axes[0].bar(['REAL (0)', 'FAKE (1)'], counts.values, color=['#4878CF','#EE6666'], edgecolor='k', width=0.5)
axes[0].set_title('(a) Class Distribution', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Article Count')
for bar, v in zip(bars, counts.values):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+30, f'{v:,}', ha='center', fontsize=10)
axes[0].set_ylim(0, counts.max()*1.15)

# Panel B: Text length distribution by class
for lbl, name, col in [(0,'REAL','#4878CF'), (1,'FAKE','#EE6666')]:
    vals = df[df['label_bin']==lbl]['text_len'].clip(0, 2000)
    axes[1].hist(vals, bins=40, alpha=0.6, label=name, color=col, edgecolor='none')
axes[1].set_title('(b) Article Text Length (words)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Word Count (clipped at 2000)'); axes[1].set_ylabel('Frequency')
axes[1].legend()

# Panel C: Subject breakdown with fake %
subj_fake = df.groupby('subject')['label_bin'].agg(['sum','count'])
subj_fake['pct'] = subj_fake['sum'] / subj_fake['count'] * 100
subj_fake = subj_fake.sort_values('pct', ascending=True)
colors_bar = ['#4878CF' if p < 50 else '#EE6666' for p in subj_fake['pct']]
axes[2].barh(subj_fake.index, subj_fake['pct'], color=colors_bar, edgecolor='k', height=0.6)
axes[2].axvline(50, color='k', ls='--', lw=0.8)
axes[2].set_title('(c) Fake % by Subject', fontsize=12, fontweight='bold')
axes[2].set_xlabel('% Fake Articles')

plt.suptitle('Figure 1: EDA — Class Balance, Text Lengths, and Subject Breakdown', 
             fontsize=11, y=1.02)
plt.tight_layout()
fig.savefig(f"{FIG_DIR}/fig1_eda_b3.png", dpi=150, bbox_inches='tight')
plt.close()
print("fig1_eda_b3.png saved")
""")

# Cell 5: Feature engineering
code("""
# Concatenate title + text
df['full_text'] = df['title'].str.lower() + ' ' + df['text'].str.lower()

# Subject one-hot
subj_dummies = pd.get_dummies(df['subject'], prefix='subj', drop_first=False)
subj_arr = subj_dummies.values.astype(float)
subj_names = subj_dummies.columns.tolist()

# Structural features: title_len, text_len
struct_arr = df[['title_len', 'text_len']].values.astype(float)
# Normalise
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

X_struct = np.hstack([subj_arr, struct_arr])  # will scale numeric part later
y = df['label_bin'].values

print(f"Total samples: {len(y)} | Fake: {y.sum()} | Real: {(1-y).sum()}")
print(f"Struct features: {X_struct.shape[1]}")
""")

# Cell 6: Train/val/test split
code("""
X_text = df['full_text'].values

X_text_tr, X_text_tmp, X_struct_tr, X_struct_tmp, y_tr, y_tmp = train_test_split(
    X_text, X_struct, y, test_size=0.30, stratify=y, random_state=SEED)
X_text_val, X_text_te, X_struct_val, X_struct_te, y_val, y_te = train_test_split(
    X_text_tmp, X_struct_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

print(f"Train: {len(y_tr)} | Val: {len(y_val)} | Test: {len(y_te)}")
print(f"Train fake rate: {y_tr.mean():.4f} | Val: {y_val.mean():.4f} | Test: {y_te.mean():.4f}")

# TF-IDF on train
tfidf = TfidfVectorizer(max_features=25000, ngram_range=(1, 2),
                         sublinear_tf=True, min_df=3, random_state=SEED)
X_tfidf_tr  = tfidf.fit_transform(X_text_tr)
X_tfidf_val = tfidf.transform(X_text_val)
X_tfidf_te  = tfidf.transform(X_text_te)

# Scale struct
from scipy.sparse import csr_matrix
struct_scaler = StandardScaler()
X_struct_tr_s  = struct_scaler.fit_transform(X_struct_tr)
X_struct_val_s = struct_scaler.transform(X_struct_val)
X_struct_te_s  = struct_scaler.transform(X_struct_te)

# Combined sparse matrices
X_comb_tr  = hstack([X_tfidf_tr,  csr_matrix(X_struct_tr_s)])
X_comb_val = hstack([X_tfidf_val, csr_matrix(X_struct_val_s)])
X_comb_te  = hstack([X_tfidf_te,  csr_matrix(X_struct_te_s)])
print("TF-IDF dim:", X_tfidf_tr.shape[1], "| Combined dim:", X_comb_tr.shape[1])
""")

# Cell 7: Train models
code("""
def eval_model(clf, X_tr, y_tr, X_te, y_te, name, t=0.5):
    clf.fit(X_tr, y_tr)
    if hasattr(clf, 'predict_proba'):
        proba = clf.predict_proba(X_te)[:, 1]
    else:
        proba = clf.decision_function(X_te)
        proba = (proba - proba.min()) / (proba.max() - proba.min() + 1e-9)
    pred = (proba >= t).astype(int)
    return {
        'name': name,
        'clf': clf,
        'proba': proba,
        'pred': pred,
        'acc':  accuracy_score(y_te, pred),
        'prec': precision_score(y_te, pred, zero_division=0),
        'rec':  recall_score(y_te, pred, zero_division=0),
        'f1':   f1_score(y_te, pred, zero_division=0),
        'prauc': average_precision_score(y_te, proba),
        'rocauc': roc_auc_score(y_te, proba),
    }

models = {}

# Logistic Regression
lr = LogisticRegression(C=0.5, max_iter=1000, solver='lsqr', random_state=SEED)
models['LR'] = eval_model(lr, X_comb_tr, y_tr, X_comb_te, y_te, 'Logistic Regression')

# Linear SVM (calibrated)
svm = CalibratedClassifierCV(LinearSVC(C=0.5, max_iter=2000, random_state=SEED), cv=3)
models['SVM'] = eval_model(svm, X_comb_tr, y_tr, X_comb_te, y_te, 'Linear SVM')

# Random Forest (on SVD-compressed features)
from sklearn.decomposition import TruncatedSVD
svd = TruncatedSVD(n_components=50, random_state=SEED)
X_svd_tr  = svd.fit_transform(X_tfidf_tr)
X_svd_te  = svd.transform(X_tfidf_te)
X_rf_tr   = np.hstack([X_svd_tr,  X_struct_tr_s])
X_rf_te   = np.hstack([X_svd_te,  X_struct_te_s])
rf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=SEED, n_jobs=-1)
models['RF'] = eval_model(rf, X_rf_tr, y_tr, X_rf_te, y_te, 'Random Forest (SVD-50)')

for k, m in models.items():
    print(f"{m['name']:30s}  Acc={m['acc']:.4f}  Prec={m['prec']:.4f}  Rec={m['rec']:.4f}  F1={m['f1']:.4f}  PR-AUC={m['prauc']:.4f}  ROC-AUC={m['rocauc']:.4f}")
""")

# Cell 8: Threshold tuning on val
code("""
# Tune threshold for LR on validation set
lr.fit(X_comb_tr, y_tr)
val_proba = lr.predict_proba(X_comb_val)[:, 1]

best_t, best_f1 = 0.5, 0.0
for t in np.arange(0.1, 0.9, 0.01):
    preds = (val_proba >= t).astype(int)
    f = f1_score(y_val, preds, zero_division=0)
    if f > best_f1:
        best_f1, best_t = f, t

print(f"Best val threshold: t*={best_t:.2f}  val-F1={best_f1:.4f}")

# Re-evaluate best model on test with tuned threshold
te_proba_lr = lr.predict_proba(X_comb_te)[:, 1]
te_pred_lr  = (te_proba_lr >= best_t).astype(int)
print("LR test (t*):")
print(classification_report(y_te, te_pred_lr, target_names=['REAL','FAKE']))
models['LR']['best_t'] = best_t
models['LR']['pred_tuned'] = te_pred_lr
models['LR']['proba'] = te_proba_lr
""")

# Cell 9: Figure 2 - ROC/PR curves + confusion matrix
code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# Panel A: ROC curves
from sklearn.metrics import roc_curve
colors_m = {'LR': '#4878CF', 'SVM': '#EE6666', 'RF': '#6ACC65'}
for k, m in models.items():
    fpr, tpr, _ = roc_curve(y_te, m['proba'])
    axes[0].plot(fpr, tpr, lw=2, color=colors_m[k],
                 label=f"{m['name']} (AUC={m['rocauc']:.4f})")
axes[0].plot([0,1],[0,1],'k--',lw=0.8)
axes[0].set_xlabel('False Positive Rate'); axes[0].set_ylabel('True Positive Rate')
axes[0].set_title('(a) ROC Curves', fontsize=12, fontweight='bold')
axes[0].legend(fontsize=8)

# Panel B: PR curves
from sklearn.metrics import precision_recall_curve
for k, m in models.items():
    p, r, _ = precision_recall_curve(y_te, m['proba'])
    axes[1].plot(r, p, lw=2, color=colors_m[k],
                 label=f"{m['name']} (PR-AUC={m['prauc']:.4f})")
axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision')
axes[1].set_title('(b) Precision-Recall Curves', fontsize=12, fontweight='bold')
axes[1].legend(fontsize=8)

# Panel C: Confusion matrix for best model (LR tuned)
cm = confusion_matrix(y_te, models['LR']['pred_tuned'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[2],
            xticklabels=['REAL','FAKE'], yticklabels=['REAL','FAKE'])
axes[2].set_xlabel('Predicted'); axes[2].set_ylabel('True')
axes[2].set_title(f"(c) LR Confusion Matrix (t*={models['LR']['best_t']:.2f})", 
                  fontsize=12, fontweight='bold')

plt.suptitle('Figure 2: ROC Curves, PR Curves, and Confusion Matrix', fontsize=11, y=1.02)
plt.tight_layout()
fig.savefig(f"{FIG_DIR}/fig2_roc_pr_cm_b3.png", dpi=150, bbox_inches='tight')
plt.close()
print("fig2_roc_pr_cm_b3.png saved")
""")

# Cell 10: Ablation study
code("""
# Ablation: Text-only vs Struct-only vs Combined
ablation_results = []

for feat_name, X_tr_a, X_te_a in [
    ('Text Only', X_tfidf_tr, X_tfidf_te),
    ('Struct Only', csr_matrix(X_struct_tr_s), csr_matrix(X_struct_te_s)),
    ('Combined', X_comb_tr, X_comb_te),
]:
    clf = LogisticRegression(C=0.5, max_iter=1000, solver='lsqr', random_state=SEED)
    clf.fit(X_tr_a, y_tr)
    # tune threshold on val
    if feat_name == 'Text Only':
        X_val_a = X_tfidf_val
    elif feat_name == 'Struct Only':
        X_val_a = csr_matrix(X_struct_val_s)
    else:
        X_val_a = X_comb_val
    vp = clf.predict_proba(X_val_a)[:, 1]
    bt, bf = 0.5, 0.0
    for t in np.arange(0.1, 0.9, 0.01):
        f = f1_score(y_val, (vp >= t).astype(int), zero_division=0)
        if f > bf: bf, bt = f, t
    tp = clf.predict_proba(X_te_a)[:, 1]
    pred_a = (tp >= bt).astype(int)
    ablation_results.append({
        'Feature Set': feat_name,
        't*': round(bt, 2),
        'Prec': round(precision_score(y_te, pred_a, zero_division=0), 4),
        'Rec':  round(recall_score(y_te, pred_a, zero_division=0), 4),
        'F1':   round(f1_score(y_te, pred_a, zero_division=0), 4),
        'PR-AUC': round(average_precision_score(y_te, tp), 4),
        'ROC-AUC': round(roc_auc_score(y_te, tp), 4),
        'proba': tp,
    })

abl_df = pd.DataFrame(ablation_results).drop(columns=['proba'])
print(abl_df.to_string(index=False))
""")

# Cell 11: Figure 3 - Ablation + top features
code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Panel A: Ablation bar chart
abl_plot = pd.DataFrame(ablation_results).set_index('Feature Set')
x = np.arange(len(abl_plot))
w = 0.25
axes[0].bar(x - w, abl_plot['F1'],     width=w, label='F1',     color='#4878CF', edgecolor='k')
axes[0].bar(x,     abl_plot['PR-AUC'], width=w, label='PR-AUC', color='#EE6666', edgecolor='k')
axes[0].bar(x + w, abl_plot['ROC-AUC'],width=w, label='ROC-AUC',color='#6ACC65', edgecolor='k')
axes[0].set_xticks(x); axes[0].set_xticklabels(abl_plot.index, fontsize=10)
axes[0].set_ylim(0, 1.15); axes[0].set_title('(a) Ablation Study (Logistic Regression)', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Score'); axes[0].legend()
for xi, f1v, prav, rocv in zip(x, abl_plot['F1'], abl_plot['PR-AUC'], abl_plot['ROC-AUC']):
    axes[0].text(xi - w, f1v + 0.01, f'{f1v:.3f}', ha='center', fontsize=8)
    axes[0].text(xi,     prav + 0.01, f'{prav:.3f}', ha='center', fontsize=8)
    axes[0].text(xi + w, rocv + 0.01, f'{rocv:.3f}', ha='center', fontsize=8)

# Panel B: Top LR coefficients (combined, TF-IDF features)
lr_final = LogisticRegression(C=0.5, max_iter=1000, solver='lsqr', random_state=SEED)
lr_final.fit(X_comb_tr, y_tr)
# Only TF-IDF part
feat_names = tfidf.get_feature_names_out().tolist()
coef = lr_final.coef_[0][:len(feat_names)]
top_pos = np.argsort(coef)[-15:]
top_neg = np.argsort(coef)[:15]
top_idx = np.concatenate([top_neg, top_pos])
top_coef = coef[top_idx]
top_names = [feat_names[i] for i in top_idx]
colors_bar = ['#4878CF' if c < 0 else '#EE6666' for c in top_coef]
y_pos = np.arange(len(top_idx))
axes[1].barh(y_pos, top_coef, color=colors_bar, edgecolor='k', height=0.7)
axes[1].set_yticks(y_pos); axes[1].set_yticklabels(top_names, fontsize=8)
axes[1].axvline(0, color='k', lw=0.8)
axes[1].set_title('(b) Top-15 LR Coefficients\n(blue=REAL, red=FAKE)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Coefficient Value')

plt.suptitle('Figure 3: Ablation Study and Top Discriminative Features', fontsize=11, y=1.02)
plt.tight_layout()
fig.savefig(f"{FIG_DIR}/fig3_ablation_and_features_b3.png", dpi=150, bbox_inches='tight')
plt.close()
print("fig3_ablation_and_features_b3.png saved")
""")

# Cell 12: Final summary
code("""
print("=" * 70)
print("FINAL TEST-SET RESULTS SUMMARY")
print("=" * 70)
for k, m in models.items():
    print(f"{m['name']:35s}  F1={m['f1']:.4f}  PR-AUC={m['prauc']:.4f}  ROC-AUC={m['rocauc']:.4f}")
print()
print("ABLATION STUDY")
print(abl_df.to_string(index=False))
print()
print("Best model: Logistic Regression (Combined Text + Metadata)")
t_star = models['LR']['best_t']
pred_star = models['LR']['pred_tuned']
print(f"  t*={t_star:.2f}  F1={f1_score(y_te, pred_star):.4f}  "
      f"Prec={precision_score(y_te, pred_star):.4f}  Rec={recall_score(y_te, pred_star):.4f}")
print(f"  PR-AUC={models['LR']['prauc']:.4f}  ROC-AUC={models['LR']['rocauc']:.4f}")
print()
cm = confusion_matrix(y_te, pred_star)
print(f"  Confusion matrix: TP={cm[1,1]}  FN={cm[1,0]}  FP={cm[0,1]}  TN={cm[0,0]}")
print()
print("3 figures saved to", FIG_DIR)
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata['kernelspec'] = {
    "display_name": "Python 3 (ipykernel)",
    "language": "python",
    "name": "py314"
}
nb.metadata['language_info'] = {"name": "python", "version": "3.14.0"}

with open(NB_PATH, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print(f"Notebook written: {NB_PATH}")
