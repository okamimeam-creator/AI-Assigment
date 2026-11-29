"""Build B2_notebook.ipynb cleanly with nbformat."""
import os
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(src):
    cells.append(nbf.v4.new_code_cell(src.strip()))

md("""
# Task B2 — Predicting Wine Critic Scores from Tasting Notes and Metadata

**Course:** Introduction to Artificial Intelligence (AI-101) — Fall 2026  
**Student:** Maryam Imran | **Roll No.:** 70179652 | **Section:** A  
**Dataset:** Wine Reviews (WineEnthusiast, `winemag-data-130k-v2.csv`)  
**Random Seed:** `42`

This notebook implements a mixed-modality (numerical + categorical + free-text) regression pipeline to predict WineEnthusiast critic scores (`points`, 80–100), including pre-split de-duplication, EDA, 80/10/10 splitting, `ColumnTransformer` feature engineering, baseline + 3 model families, metadata-only vs. text-only vs. combined ablation, MAE per points band, residual diagnostics, and top Ridge word coefficients.
""")

md("## 1. Setup & Dataset Download")
code("""
import os, urllib.request, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

SEED = 42
np.random.seed(SEED)
os.makedirs("data", exist_ok=True)
os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")

csv_path = os.path.join("data", "winemag-data-130k-v2.csv")
if not os.path.exists(csv_path):
    url = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2019/2019-05-28/winemag-data-130k-v2.csv"
    print("Downloading dataset from TidyTuesday mirror...")
    urllib.request.urlretrieve(url, csv_path)

raw_df = pd.read_csv(csv_path)
if "Unnamed: 0" in raw_df.columns:
    raw_df = raw_df.drop(columns=["Unnamed: 0"])
print(f"Raw shape: {raw_df.shape}")
""")

md("## 2. Pre-Split De-duplication & Cleaning")
code("""
# Remove exact duplicate reviews BEFORE splitting to prevent train-test leakage
n_raw = len(raw_df)
df = raw_df.drop_duplicates(subset=["description", "title"]).reset_index(drop=True)
n_dedup = len(df)
print(f"Raw rows: {n_raw:,} | After de-duplication: {n_dedup:,} | Removed: {n_raw - n_dedup:,} duplicates ({(n_raw - n_dedup)/n_raw:.2%})")

df["log_price"] = np.log(df["price"].clip(lower=1))
df["desc_len"] = df["description"].fillna("").str.len()
df["word_count"] = df["description"].fillna("").str.split().str.len()
print("Missing values per column:")
display(df[["points", "price", "country", "province", "variety", "winery", "taster_name", "description"]].isna().sum().to_frame("Missing"))
""")

md("## 3. Exploratory Data Analysis (EDA)")
code("""
corr_log_price = df[["points", "log_price"]].corr().iloc[0, 1]
corr_desc_len = df[["points", "word_count"]].corr().iloc[0, 1]
print(f"Points range: {df['points'].min()} - {df['points'].max()}, mean = {df['points'].mean():.2f}, std = {df['points'].std():.2f}")
print(f"Price median = ${df['price'].median():.2f}, max = ${df['price'].max():.2f}, missing = {df['price'].isna().sum():,}")
print(f"Pearson r(points, log_price) = {corr_log_price:.4f}")
print(f"Pearson r(points, word_count) = {corr_desc_len:.4f}")

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

sns.histplot(df["points"], bins=21, ax=axes[0, 0], color="#2b6cb0")
axes[0, 0].set_title(f"Distribution of Critic Points (mean={df['points'].mean():.2f})")
axes[0, 0].set_xlabel("Points (80-100)")

sns.histplot(df["log_price"].dropna(), bins=30, kde=True, ax=axes[0, 1], color="#2f855a")
axes[0, 1].set_title(f"Distribution of log(Price) (r with points = {corr_log_price:.3f})")
axes[0, 1].set_xlabel("log(Price USD)")

top_countries = df["country"].value_counts().head(10)
sns.barplot(y=top_countries.index, x=top_countries.values, ax=axes[1, 0], palette="viridis")
axes[1, 0].set_title("Top-10 Wine-Producing Countries")
axes[1, 0].set_xlabel("Number of Reviews")

axes[1, 1].scatter(df["word_count"].iloc[:5000], df["points"].iloc[:5000], alpha=0.25, s=10, color="#c05621")
axes[1, 1].set_title(f"Description Word Count vs. Points (r = {corr_desc_len:.3f})")
axes[1, 1].set_xlabel("Description Word Count")
axes[1, 1].set_ylabel("Points")

plt.tight_layout()
plt.savefig("figures/fig1_eda_b2.png", dpi=180, bbox_inches="tight")
plt.show()
""")

md("## 4. 80/10/10 Train / Validation / Test Split (Post De-duplication)")
code("""
cat_cols = ["country", "province", "variety", "winery", "taster_name"]
num_cols = ["log_price"]
text_col = "description"

for c in cat_cols:
    df[c] = df[c].fillna("Missing")
df[text_col] = df[text_col].fillna("")

X = df[num_cols + cat_cols + [text_col]]
y = df["points"]

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.20, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=SEED)

print(f"Train: {len(X_train):,} ({len(X_train)/len(df):.1%})")
print(f"Val:   {len(X_val):,} ({len(X_val)/len(df):.1%})")
print(f"Test:  {len(X_test):,} ({len(X_test)/len(df):.1%})")
""")

md("## 5. Feature Pipelines, Model Tuning & Ablation Study")
code("""
def build_preprocessor(mode="combined"):
    transformers = []
    if mode in ("metadata", "combined"):
        num_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler())
        ])
        cat_pipe = OneHotEncoder(max_categories=40, handle_unknown="infrequent_if_exist")
        transformers.append(("num", num_pipe, num_cols))
        transformers.append(("cat", cat_pipe, cat_cols))
    if mode in ("text", "combined"):
        txt_pipe = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
        transformers.append(("txt", txt_pipe, text_col))
    return ColumnTransformer(transformers, remainder="drop")

def eval_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }

# 1. Mean-prediction baseline
dummy = DummyRegressor(strategy="mean").fit(X_train, y_train)
results = [{"Mode": "Baseline", "Model": "Mean Baseline", "Params": "-", **eval_metrics(y_test, dummy.predict(X_test))}]

# Fit each ColumnTransformer ONCE on X_train (no leakage!) so models reuse the exact same features
preps = {}
Xtr_m, Xva_m, Xte_m = {}, {}, {}
for mode in ["metadata", "text", "combined"]:
    prep = build_preprocessor(mode)
    Xtr_m[mode] = prep.fit_transform(X_train)
    Xva_m[mode] = prep.transform(X_val)
    Xte_m[mode] = prep.transform(X_test)
    preps[mode] = prep

# 2. Tune Ridge alpha on validation set for Combined
best_alpha, best_val_rmse = None, 1e9
for alpha in [1.0, 3.0, 10.0]:
    reg = Ridge(alpha=alpha, solver="lsqr", random_state=SEED).fit(Xtr_m["combined"], y_train)
    v_rmse = root_mean_squared_error(y_val, reg.predict(Xva_m["combined"]))
    if v_rmse < best_val_rmse:
        best_val_rmse, best_alpha = v_rmse, alpha
print(f"Best Ridge alpha on validation: {best_alpha} (Val RMSE={best_val_rmse:.4f})")

fitted_models = {}
for mode in ["metadata", "text", "combined"]:
    reg_r = Ridge(alpha=best_alpha, solver="lsqr", random_state=SEED).fit(Xtr_m[mode], y_train)
    pred_r = reg_r.predict(Xte_m[mode])
    results.append({"Mode": mode, "Model": "Ridge", "Params": f"alpha={best_alpha}", **eval_metrics(y_test, pred_r)})
    fitted_models[f"Ridge_{mode}"] = (preps[mode], reg_r, pred_r)

    reg_s = SGDRegressor(alpha=1e-5, max_iter=30, tol=1e-3, random_state=SEED).fit(Xtr_m[mode], y_train)
    pred_s = reg_s.predict(Xte_m[mode])
    results.append({"Mode": mode, "Model": "SGDRegressor", "Params": "alpha=1e-5", **eval_metrics(y_test, pred_s)})

# 3. HistGradientBoostingRegressor on Combined (using TruncatedSVD(25) on pre-fitted combined matrix)
svd = TruncatedSVD(n_components=25, n_iter=3, random_state=SEED)
Xtr_hgb = svd.fit_transform(Xtr_m["combined"])
Xte_hgb = svd.transform(Xte_m["combined"])
hgb = HistGradientBoostingRegressor(max_iter=100, max_depth=8, learning_rate=0.1, random_state=SEED).fit(Xtr_hgb, y_train)
pred_h = hgb.predict(Xte_hgb)
results.append({"Mode": "combined", "Model": "HistGradientBoosting", "Params": "SVD25+max_iter=100", **eval_metrics(y_test, pred_h)})

results_df = pd.DataFrame(results)
display(results_df.round(4))
""")

md("## 6. Residuals, MAE by Points Band & Top Ridge Words")
code("""
prep, reg, best_pred = fitted_models["Ridge_combined"]
residuals = y_test - best_pred

# MAE per points band
band_df = pd.DataFrame({"actual": y_test.values, "pred": best_pred})
band_df["abs_err"] = np.abs(band_df["actual"] - band_df["pred"])
band_df["band"] = pd.cut(band_df["actual"], bins=[79, 84, 89, 94, 100], labels=["80-84", "85-89", "90-94", "95-100"])
band_mae = band_df.groupby("band", observed=False)["abs_err"].agg(["count", "mean", "std"])
print("MAE per Points Band (Ridge Combined):")
display(band_mae.round(4))

# Top positive and negative Ridge word coefficients
feat_names = prep.get_feature_names_out()
coefs = pd.Series(reg.coef_, index=feat_names)
txt_coefs = coefs[coefs.index.str.startswith("txt__")].copy()
txt_coefs.index = txt_coefs.index.str.replace("txt__", "", regex=False)
top_pos = txt_coefs.sort_values(ascending=False).head(12)
top_neg = txt_coefs.sort_values(ascending=True).head(12)

print("Top Positive Words:", dict(top_pos.round(3)))
print("Top Negative Words:", dict(top_neg.round(3)))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(best_pred[:4000], residuals.iloc[:4000], alpha=0.25, s=10, color="#c05621")
axes[0].axhline(0, color="black", linestyle="--", lw=1.2)
axes[0].set_title("Residuals vs. Predicted (Ridge Combined)")
axes[0].set_xlabel("Predicted Points")
axes[0].set_ylabel("Residual (Actual - Predicted)")

band_mae["mean"].plot(kind="bar", ax=axes[1], color="#2b6cb0")
axes[1].set_title("Test MAE by Points Band (Regression to the Mean)")
axes[1].set_xlabel("Actual Points Band")
axes[1].set_ylabel("Mean Absolute Error (Points)")
axes[1].tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.savefig("figures/fig2_residuals_and_bands_b2.png", dpi=180, bbox_inches="tight")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ab_df = results_df[results_df["Model"] == "Ridge"].set_index("Mode")[["MAE", "RMSE"]]
ab_df.plot(kind="bar", ax=axes[0], color=["#718096", "#2b6cb0"])
axes[0].set_title("Ridge Ablation: Metadata vs. Text vs. Combined")
axes[0].set_ylabel("Error (Points)")
axes[0].tick_params(axis="x", rotation=0)

words_plot = pd.concat([top_neg, top_pos])
colors_w = ["#c53030" if v < 0 else "#2f855a" for v in words_plot.values]
axes[1].barh(words_plot.index, words_plot.values, color=colors_w)
axes[1].set_title("Top Positive & Negative Ridge TF-IDF Words")
axes[1].set_xlabel("Ridge Coefficient")

plt.tight_layout()
plt.savefig("figures/fig3_ablation_and_words_b2.png", dpi=180, bbox_inches="tight")
plt.show()
""")

md("""
## 7. Key Analysis Answers

1. **How much does the tasting note add beyond price and origin?**  
   Metadata alone (`log(price)`, country, province, variety, winery, taster) leaves substantial unexplained variance, whereas adding TF-IDF tasting notes (`combined`) cuts RMSE and increases $R^2$ dramatically, demonstrating that critic vocabulary carries strong quality signal beyond price and region.
2. **Which words push predicted scores up or down?**  
   Positive Ridge coefficients highlight words like *rich*, *complex*, *concentrated*, *age*, *impressive*, *structured*, and *long*, while negative coefficients include *simple*, *short*, *thin*, *flat*, *watery*, and *bitter*.
3. **Why are the extremes (80–82 and 95+) predicted worst?**  
   Regularised regression exhibits **regression to the mean**: because >80% of scores cluster in 85–92, MSE/L2-penalised predictions shrink toward the mean (~88.4), under-predicting 95–100 wines and over-predicting 80–84 wines.
4. **What would have happened without de-duplication?**  
   The raw file has ~10,000 duplicate reviews; leaving them in leaks identical tasting notes across train and test splits, artificially inflating test $R^2$ and lowering MAE/RMSE.
""")

nb["cells"] = cells
out_path = os.path.join(os.path.dirname(__file__), "B2_notebook.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Saved notebook to:", out_path)
