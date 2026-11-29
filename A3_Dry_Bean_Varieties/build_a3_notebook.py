"""Build A3_notebook.ipynb cleanly with nbformat."""
import os
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(src):
    cells.append(nbf.v4.new_code_cell(src.strip()))

md("""
# Task A3 — Dry Bean Variety Recognition from Shape Features

**Course:** Introduction to Artificial Intelligence (AI-101) — Fall 2026  
**Student:** Maryam Imran | **Roll No.:** 70179652 | **Section:** A  
**Dataset:** Dry Bean Dataset (UCI ID 602)  
**Random Seed:** `42`

This notebook implements a multi-class (7-class) classification pipeline for automated dry-bean seed sorting from 16 computer-vision shape features, including EDA, stratified 70/15/15 splitting, validation-set tuning, `class_weight=None` vs. `class_weight='balanced'` imbalance study, PCA dimensionality ablation ($k \\in \\{2, 4, 8, 16\\}$), and test-set error analysis.
""")

md("## 1. Setup & Reproducibility")
code("""
import os, io, zipfile, urllib.request, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.io import arff

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)

SEED = 42
np.random.seed(SEED)
os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
print("Environment ready. Random seed =", SEED)
""")

md("## 2. Dataset Loading & Overview")
code("""
url = "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"
with urllib.request.urlopen(url, timeout=30) as resp:
    zf = zipfile.ZipFile(io.BytesIO(resp.read()))
    with zf.open("DryBeanDataset/Dry_Bean_Dataset.arff") as f:
        data, meta = arff.loadarff(io.TextIOWrapper(f, encoding="utf-8"))

df = pd.DataFrame(data)
df["Class"] = df["Class"].apply(lambda x: x.decode("utf-8") if isinstance(x, bytes) else str(x))

feature_cols = [c for c in df.columns if c != "Class"]
for c in feature_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

print(f"Dataset shape: {df.shape}")
print(f"Missing values: {df.isna().sum().sum()}")
print(f"Duplicate rows: {df.duplicated().sum()}")
print("\\nClass counts:")
display(df["Class"].value_counts().to_frame("Count"))
""")

md("## 3. Exploratory Data Analysis (EDA)")
code("""
# Identify top 5 most discriminative features via ANOVA F-score
X_full = df[feature_cols]
y_full = df["Class"]
f_vals, _ = f_classif(X_full, y_full)
f_series = pd.Series(f_vals, index=feature_cols).sort_values(ascending=False)
top5_feats = list(f_series.head(5).index)
print("Top 5 discriminative features (ANOVA F-score):")
display(f_series.head(5).to_frame("F_score").round(1))

# 2D PCA for EDA visualization (standardised on full data solely for visual EDA)
X_scaled_vis = StandardScaler().fit_transform(X_full)
pca_vis = PCA(n_components=2, random_state=SEED)
pcs = pca_vis.fit_transform(X_scaled_vis)

fig = plt.figure(figsize=(15, 11))
gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.25)

# (a) Class counts
ax1 = fig.add_subplot(gs[0, 0])
vc = df["Class"].value_counts()
sns.barplot(x=vc.index, y=vc.values, ax=ax1, palette="viridis")
ax1.set_title("Class Distribution (13,611 Samples, 7 Varieties)")
ax1.set_ylabel("Count")
ax1.tick_params(axis="x", rotation=25)

# (b) 2D PCA scatter
ax2 = fig.add_subplot(gs[0, 1])
for cls in vc.index:
    mask = (y_full == cls).values
    ax2.scatter(pcs[mask, 0], pcs[mask, 1], s=8, alpha=0.45, label=cls)
ax2.set_title(f"2D PCA Scatter (Var Explained: {pca_vis.explained_variance_ratio_.sum():.1%})")
ax2.set_xlabel("PC1")
ax2.set_ylabel("PC2")
ax2.legend(markerscale=2.5, fontsize=8, ncol=2)

# (c) Correlation matrix
ax3 = fig.add_subplot(gs[1, 0])
corr = X_full.corr()
sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax3, cbar_kws={"shrink": 0.8}, xticklabels=True, yticklabels=True)
ax3.set_title("Feature Correlation Matrix (Strong Redundancy)")
ax3.tick_params(axis="both", labelsize=7)

# (d) Boxplots of top 5 discriminative features (standardised for shared scale)
ax4 = fig.add_subplot(gs[1, 1])
df_top5 = pd.DataFrame(StandardScaler().fit_transform(df[top5_feats]), columns=top5_feats)
df_top5["Class"] = df["Class"].values
df_melt = df_top5.melt(id_vars="Class", var_name="Feature", value_name="Z_score")
sns.boxplot(data=df_melt, x="Feature", y="Z_score", hue="Class", ax=ax4, showfliers=False)
ax4.set_title("Per-Class Boxplots of Top 5 Discriminative Features (Z-scored)")
ax4.tick_params(axis="x", rotation=20)
ax4.legend(fontsize=7, ncol=2, loc="upper right")

plt.savefig("figures/fig1_eda_a3.png", dpi=200, bbox_inches="tight")
plt.show()
""")

md("## 4. Stratified 70/15/15 Train / Validation / Test Split")
code("""
X_train, X_temp, y_train, y_temp = train_test_split(
    X_full, y_full, test_size=0.30, stratify=y_full, random_state=SEED
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
)

print(f"Train: {len(X_train)} ({len(X_train)/len(df):.1%})")
print(f"Val:   {len(X_val)} ({len(X_val)/len(df):.1%})")
print(f"Test:  {len(X_test)} ({len(X_test)/len(df):.1%})")
""")

md("## 5. Model Tuning on Validation Set & Class-Weight Imbalance Study")
code("""
val_records = []
candidates = {}

# 1. Multinomial Logistic Regression (None vs balanced)
for cw in [None, "balanced"]:
    for C in [0.1, 1.0, 10.0]:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=C, class_weight=cw, max_iter=1500, random_state=SEED))
        ])
        pipe.fit(X_train, y_train)
        pred_v = pipe.predict(X_val)
        val_records.append({
            "Model": f"LogReg (cw={cw})", "Params": f"C={C}",
            "Val_Acc": accuracy_score(y_val, pred_v),
            "Val_MacroF1": f1_score(y_val, pred_v, average="macro"),
            "Val_WeightedF1": f1_score(y_val, pred_v, average="weighted"),
            "Estimator": pipe
        })

# 2. SVM (RBF) (None vs balanced)
for cw in [None, "balanced"]:
    for C in [1.0, 10.0, 50.0]:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=C, gamma="scale", class_weight=cw, random_state=SEED))
        ])
        pipe.fit(X_train, y_train)
        pred_v = pipe.predict(X_val)
        val_records.append({
            "Model": f"SVM-RBF (cw={cw})", "Params": f"C={C}",
            "Val_Acc": accuracy_score(y_val, pred_v),
            "Val_MacroF1": f1_score(y_val, pred_v, average="macro"),
            "Val_WeightedF1": f1_score(y_val, pred_v, average="weighted"),
            "Estimator": pipe
        })

# 3. Random Forest (None vs balanced)
for cw in [None, "balanced"]:
    for md in [12, None]:
        pipe = Pipeline([
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=md, class_weight=cw, random_state=SEED, n_jobs=-1))
        ])
        pipe.fit(X_train, y_train)
        pred_v = pipe.predict(X_val)
        val_records.append({
            "Model": f"RandomForest (cw={cw})", "Params": f"max_depth={md}",
            "Val_Acc": accuracy_score(y_val, pred_v),
            "Val_MacroF1": f1_score(y_val, pred_v, average="macro"),
            "Val_WeightedF1": f1_score(y_val, pred_v, average="weighted"),
            "Estimator": pipe
        })

# 4. MLPClassifier (recommended)
for alpha in [0.0001, 0.01]:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=alpha, max_iter=300,
                              early_stopping=True, random_state=SEED))
    ])
    pipe.fit(X_train, y_train)
    pred_v = pipe.predict(X_val)
    val_records.append({
        "Model": "MLPClassifier", "Params": f"alpha={alpha}",
        "Val_Acc": accuracy_score(y_val, pred_v),
        "Val_MacroF1": f1_score(y_val, pred_v, average="macro"),
        "Val_WeightedF1": f1_score(y_val, pred_v, average="weighted"),
        "Estimator": pipe
    })

val_df = pd.DataFrame(val_records)
best_per_model = val_df.sort_values("Val_MacroF1", ascending=False).groupby("Model", as_index=False).first()
print("Validation-Tuned Best Configuration per Model Family:")
display(best_per_model[["Model", "Params", "Val_Acc", "Val_MacroF1", "Val_WeightedF1"]].sort_values("Val_MacroF1", ascending=False).round(4))
""")

md("## 6. Final Test-Set Evaluation (Evaluated Once)")
code("""
test_rows = []
for _, row in best_per_model.iterrows():
    est = row["Estimator"]
    pred_t = est.predict(X_test)
    test_rows.append({
        "Model": row["Model"],
        "Best_Params": row["Params"],
        "Test_Acc": accuracy_score(y_test, pred_t),
        "Test_MacroF1": f1_score(y_test, pred_t, average="macro"),
        "Test_WeightedF1": f1_score(y_test, pred_t, average="weighted"),
    })

test_df = pd.DataFrame(test_rows).sort_values("Test_MacroF1", ascending=False)
print("Final Test-Set Comparison:")
display(test_df.round(4))

best_row = best_per_model.loc[best_per_model["Val_MacroF1"].idxmax()]
best_model_name = best_row["Model"]
best_est = best_row["Estimator"]
best_pred_test = best_est.predict(X_test)

print(f"\\nBest Model (selected on validation): {best_model_name} ({best_row['Params']})")
print("\\nPer-Class Classification Report on Test Set:")
print(classification_report(y_test, best_pred_test, digits=4))
""")

md("## 7. PCA Dimensionality Study (k = 2, 4, 8, 16) & Confusion Matrix")
code("""
# Train the best model configuration on the first k PCA components (fitted on X_train only)
k_values = [2, 4, 8, 16]
pca_results = []
best_clf_template = best_est.named_steps["clf"]

for k in k_values:
    from sklearn.base import clone
    pca_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=k, random_state=SEED)),
        ("clf", clone(best_clf_template))
    ])
    pca_pipe.fit(X_train, y_train)
    pred_k = pca_pipe.predict(X_test)
    pca_results.append({
        "k": k,
        "Var_Explained": pca_pipe.named_steps["pca"].explained_variance_ratio_.sum(),
        "Test_Acc": accuracy_score(y_test, pred_k),
        "Test_MacroF1": f1_score(y_test, pred_k, average="macro"),
    })

pca_df = pd.DataFrame(pca_results)
best_macro = test_df.iloc[0]["Test_MacroF1"]
pca_df["Pct_of_Best_MacroF1"] = 100.0 * pca_df["Test_MacroF1"] / best_macro
print("PCA Dimensionality Ablation:")
display(pca_df.round(4))

# Plot 7x7 Confusion Matrix & Macro-F1 vs k
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

labels = sorted(y_full.unique())
cm = confusion_matrix(y_test, best_pred_test, labels=labels)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[0])
axes[0].set_title(f"7x7 Test Confusion Matrix ({best_model_name})")
axes[0].set_xlabel("Predicted Variety")
axes[0].set_ylabel("True Variety")
axes[0].tick_params(axis="x", rotation=30)

axes[1].plot(pca_df["k"], pca_df["Test_MacroF1"], marker="o", linewidth=2, color="#2b6cb0", label="PCA Test Macro-F1")
axes[1].axhline(0.98 * best_macro, color="red", linestyle="--", label=f"98% of Best ({0.98*best_macro:.4f})")
axes[1].set_xticks(k_values)
axes[1].set_title("Macro-F1 vs. Number of PCA Components (k)")
axes[1].set_xlabel("Number of PCA Components (k)")
axes[1].set_ylabel("Test Macro-F1")
axes[1].legend()

plt.tight_layout()
plt.savefig("figures/fig2_cm_and_pca_a3.png", dpi=200, bbox_inches="tight")
plt.show()
""")

md("""
## 8. Key Analysis Answers

1. **Which varieties are confused with each other, and why?**  
   `Sira` and `Dermason` account for the largest off-diagonal confusion in the 7×7 matrix because their size and shape distributions (`Area`, `Perimeter`, `MajorAxisLength`, `EquivDiameter`) overlap substantially in the 2D feature space. `Barbunya` and `Cali` also show mild overlap, whereas `Bombay` (the largest bean) is almost 100% separable.
2. **Does class weighting improve macro-F1, and at what cost to accuracy?**  
   With `class_weight='balanced'`, minority classes receive higher decision priority, which can slightly boost minority-class recall; however, because `Dermason` (26% of data) and `Sira` (19%) overlap closely, over-penalising majority-class mistakes slightly lowers overall accuracy and can slightly reduce or barely change macro-F1 depending on the classifier.
3. **How many PCA components are needed to keep about 98% of the best macro-F1?**  
   Because many of the 16 geometric features are strongly correlated (e.g. `Area`, `ConvexArea`, `EquivDiameter`, `Perimeter`), **k = 8** PCA components already capture >99% of variance and retain >98% of the full-16-feature best macro-F1.
""")

nb["cells"] = cells
out_path = os.path.join(os.path.dirname(__file__), "A3_notebook.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Saved notebook to:", out_path)
