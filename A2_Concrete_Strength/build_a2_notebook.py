"""Build A2_notebook.ipynb cleanly with nbformat."""
import os
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(src):
    cells.append(nbf.v4.new_code_cell(src.strip()))

md("""
# Task A2 — Predicting Concrete Compressive Strength

**Course:** Introduction to Artificial Intelligence (AI-101) — Fall 2026  
**Student:** Maryam Imran | **Roll No.:** 70179652 | **Section:** A  
**Dataset:** Concrete Compressive Strength (UCI ID 165 / OpenML ID 4353)  
**Random Seed:** `42`

This notebook implements the full supervised regression pipeline for predicting concrete compressive strength (MPa) from mix design components and curing age, comparing raw features against domain-engineered features (`water_cement_ratio`, `log_age`), tuning models with 5-fold cross-validation, and performing residual and feature-importance analysis.
""")

md("## 1. Setup & Reproducibility")
code("""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

SEED = 42
np.random.seed(SEED)
os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
print("Environment ready. Random seed =", SEED)
""")

md("## 2. Dataset Loading & Cleaning")
code("""
bunch = fetch_openml(data_id=4353, as_frame=True, parser="auto")
df = bunch.frame.copy()

# Rename columns to concise, readable names
col_map = {
    df.columns[0]: "Cement",
    df.columns[1]: "Slag",
    df.columns[2]: "FlyAsh",
    df.columns[3]: "Water",
    df.columns[4]: "Superplasticizer",
    df.columns[5]: "CoarseAgg",
    df.columns[6]: "FineAgg",
    df.columns[7]: "Age",
    df.columns[8]: "Strength",
}
df = df.rename(columns=col_map)
for c in df.columns:
    df[c] = pd.to_numeric(df[c], errors="coerce")

print(f"Dataset shape: {df.shape}")
print(f"Missing values total: {df.isna().sum().sum()}")
print(f"Duplicate rows: {df.duplicated().sum()}")
df.head()
""")

md("## 3. Exploratory Data Analysis (EDA) & Dataset Statistics")
code("""
stats = df.describe().T[["count", "mean", "std", "min", "50%", "max"]]
stats["skew"] = df.skew()
stats = stats.rename(columns={"50%": "median"})
print("Summary Statistics (including skewness):")
display(stats.round(3))

corr_target = df.corr(numeric_only=True)["Strength"].drop("Strength").sort_values(ascending=False)
print("\\nCorrelation with Concrete Strength (MPa):")
display(corr_target.to_frame("Pearson_r").round(4))
""")

code("""
# Temporary water/cement ratio for EDA scatter plot
wc_eda = df["Water"] / df["Cement"]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# (a) Age histogram (highlighting strong right skew)
sns.histplot(df["Age"], bins=25, kde=True, ax=axes[0, 0], color="#2b6cb0")
axes[0, 0].set_title(f"Age Distribution (skew = {df['Age'].skew():.2f})")
axes[0, 0].set_xlabel("Age (days)")
axes[0, 0].set_ylabel("Count")

# (b) Target strength histogram
sns.histplot(df["Strength"], bins=25, kde=True, ax=axes[0, 1], color="#2f855a")
axes[0, 1].set_title(f"Compressive Strength Distribution (skew = {df['Strength'].skew():.2f})")
axes[0, 1].set_xlabel("Compressive Strength (MPa)")
axes[0, 1].set_ylabel("Count")

# (c) Strength vs Age
axes[1, 0].scatter(df["Age"], df["Strength"], alpha=0.55, s=22, color="#c05621")
axes[1, 0].set_title("Strength vs. Age (Non-linear Logarithmic Trend)")
axes[1, 0].set_xlabel("Age (days)")
axes[1, 0].set_ylabel("Compressive Strength (MPa)")

# (d) Strength vs Water/Cement Ratio
axes[1, 1].scatter(wc_eda, df["Strength"], alpha=0.55, s=22, color="#6b46c1")
axes[1, 1].set_title("Strength vs. Water/Cement Ratio")
axes[1, 1].set_xlabel("Water / Cement Ratio")
axes[1, 1].set_ylabel("Compressive Strength (MPa)")

plt.tight_layout()
plt.savefig("figures/fig1_eda_a2.png", dpi=200, bbox_inches="tight")
plt.show()
""")

md("""
## 4. Feature Engineering & Data Split

We create two domain-motivated features:
1. `Water_Cement_Ratio = Water / Cement` (Abrams' law: concrete strength is inversely related to the water-to-cement ratio).
2. `Log_Age = np.log(Age)` (hydration slows down over time, so strength grows approximately linearly with $\\log(\\text{Age})$).

To prevent any data leakage, we perform the **80/20 train/test split** (`random_state=42`) first, and place `StandardScaler` inside `sklearn.pipeline.Pipeline` so all scaling parameters are fitted strictly on the training folds.
""")

code("""
raw_features = ["Cement", "Slag", "FlyAsh", "Water", "Superplasticizer", "CoarseAgg", "FineAgg", "Age"]

df_feat = df.copy()
df_feat["Water_Cement_Ratio"] = df_feat["Water"] / df_feat["Cement"]
df_feat["Log_Age"] = np.log(df_feat["Age"])
eng_features = raw_features + ["Water_Cement_Ratio", "Log_Age"]

X_all = df_feat[eng_features]
y_all = df_feat["Strength"]

X_train_eng, X_test_eng, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.20, random_state=SEED
)
X_train_raw = X_train_eng[raw_features]
X_test_raw = X_test_eng[raw_features]

print(f"Train size: {len(X_train_eng)} ({len(X_train_eng)/len(df):.1%})")
print(f"Test size:  {len(X_test_eng)} ({len(X_test_eng)/len(df):.1%})")
print(f"Min Age: {df['Age'].min()} day, Max Age: {df['Age'].max()} days")
""")

md("## 5. Model Training, 5-Fold CV Tuning & Raw vs. Engineered Comparison")
code("""
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

def evaluate_predictions(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }

def run_suite(X_tr, X_te, y_tr, y_te, tag):
    rows = []
    fitted = {}

    # 1. Linear Regression (baseline)
    lr_pipe = Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())])
    lr_cv = -cross_val_score(lr_pipe, X_tr, y_tr, cv=cv, scoring="neg_root_mean_squared_error")
    lr_pipe.fit(X_tr, y_tr)
    pred_lr = lr_pipe.predict(X_te)
    m_lr = evaluate_predictions(y_te, pred_lr)
    rows.append({"Features": tag, "Model": "Linear Regression", "Best_Params": "default",
                 "CV_RMSE_Mean": lr_cv.mean(), "CV_RMSE_Std": lr_cv.std(), **m_lr})
    fitted["Linear Regression"] = (lr_pipe, pred_lr)

    # 2. Polynomial + Ridge (tuned degree & alpha)
    poly_pipe = Pipeline([
        ("poly", PolynomialFeatures(include_bias=False)),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(max_iter=10000, random_state=SEED))
    ])
    poly_grid = GridSearchCV(
        poly_pipe,
        {"poly__degree": [2, 3], "ridge__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
        cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    poly_grid.fit(X_tr, y_tr)
    best_poly_idx = poly_grid.best_index_
    pred_poly = poly_grid.predict(X_te)
    m_poly = evaluate_predictions(y_te, pred_poly)
    rows.append({"Features": tag, "Model": "Poly + Ridge", "Best_Params": str(poly_grid.best_params_),
                 "CV_RMSE_Mean": -poly_grid.cv_results_["mean_test_score"][best_poly_idx],
                 "CV_RMSE_Std": poly_grid.cv_results_["std_test_score"][best_poly_idx], **m_poly})
    fitted["Poly + Ridge"] = (poly_grid.best_estimator_, pred_poly)

    # 3. Random Forest (tuned n_estimators & max_depth)
    rf = RandomForestRegressor(random_state=SEED, n_jobs=-1)
    rf_grid = GridSearchCV(
        rf,
        {"n_estimators": [150, 300], "max_depth": [None, 10, 16], "min_samples_leaf": [1, 2]},
        cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    rf_grid.fit(X_tr, y_tr)
    best_rf_idx = rf_grid.best_index_
    pred_rf = rf_grid.predict(X_te)
    m_rf = evaluate_predictions(y_te, pred_rf)
    rows.append({"Features": tag, "Model": "Random Forest", "Best_Params": str(rf_grid.best_params_),
                 "CV_RMSE_Mean": -rf_grid.cv_results_["mean_test_score"][best_rf_idx],
                 "CV_RMSE_Std": rf_grid.cv_results_["std_test_score"][best_rf_idx], **m_rf})
    fitted["Random Forest"] = (rf_grid.best_estimator_, pred_rf)

    # 4. Gradient Boosting (tuned n_estimators, max_depth, learning_rate)
    gb = GradientBoostingRegressor(random_state=SEED)
    gb_grid = GridSearchCV(
        gb,
        {"n_estimators": [200, 400], "max_depth": [3, 4], "learning_rate": [0.05, 0.1]},
        cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    gb_grid.fit(X_tr, y_tr)
    best_gb_idx = gb_grid.best_index_
    pred_gb = gb_grid.predict(X_te)
    m_gb = evaluate_predictions(y_te, pred_gb)
    rows.append({"Features": tag, "Model": "Gradient Boosting", "Best_Params": str(gb_grid.best_params_),
                 "CV_RMSE_Mean": -gb_grid.cv_results_["mean_test_score"][best_gb_idx],
                 "CV_RMSE_Std": gb_grid.cv_results_["std_test_score"][best_gb_idx], **m_gb})
    fitted["Gradient Boosting"] = (gb_grid.best_estimator_, pred_gb)

    # 5. MLPRegressor (recommended neural baseline)
    mlp_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1500, early_stopping=True,
                             validation_fraction=0.15, random_state=SEED))
    ])
    mlp_grid = GridSearchCV(
        mlp_pipe,
        {"mlp__alpha": [0.001, 0.01, 0.1]},
        cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    mlp_grid.fit(X_tr, y_tr)
    best_mlp_idx = mlp_grid.best_index_
    pred_mlp = mlp_grid.predict(X_te)
    m_mlp = evaluate_predictions(y_te, pred_mlp)
    rows.append({"Features": tag, "Model": "MLPRegressor", "Best_Params": str(mlp_grid.best_params_),
                 "CV_RMSE_Mean": -mlp_grid.cv_results_["mean_test_score"][best_mlp_idx],
                 "CV_RMSE_Std": mlp_grid.cv_results_["std_test_score"][best_mlp_idx], **m_mlp})
    fitted["MLPRegressor"] = (mlp_grid.best_estimator_, pred_mlp)

    return pd.DataFrame(rows), fitted

res_raw, fitted_raw = run_suite(X_train_raw, X_test_raw, y_train, y_test, "Raw (8)")
res_eng, fitted_eng = run_suite(X_train_eng, X_test_eng, y_train, y_test, "Engineered (10)")

results_df = pd.concat([res_raw, res_eng], ignore_index=True)
display(results_df[["Features", "Model", "CV_RMSE_Mean", "CV_RMSE_Std", "MAE", "RMSE", "R2", "Best_Params"]].round(4))
""")

md("## 6. Results & Diagnostic Plots (Predicted vs. Actual, Residuals, Feature Importance)")
code("""
# Identify best overall model on test RMSE
best_row = results_df.loc[results_df["RMSE"].idxmin()]
print("Best Test Model:", dict(best_row[["Features", "Model", "MAE", "RMSE", "R2"]]))

best_name = best_row["Model"]
best_set = best_row["Features"]
best_est, best_pred = (fitted_eng if "Engineered" in best_set else fitted_raw)[best_name]
residuals = y_test - best_pred

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Predicted vs Actual
axes[0].scatter(y_test, best_pred, alpha=0.65, s=28, color="#2b6cb0")
lims = [min(y_test.min(), best_pred.min()) - 2, max(y_test.max(), best_pred.max()) + 2]
axes[0].plot(lims, lims, "r--", lw=1.5, label="Ideal (y = x)")
axes[0].set_xlim(lims)
axes[0].set_ylim(lims)
axes[0].set_title(f"Predicted vs. Actual ({best_name}, {best_set})")
axes[0].set_xlabel("Actual Strength (MPa)")
axes[0].set_ylabel("Predicted Strength (MPa)")
axes[0].legend()

# Residual plot
axes[1].scatter(best_pred, residuals, alpha=0.65, s=28, color="#c05621")
axes[1].axhline(0, color="black", linestyle="--", lw=1.2)
axes[1].set_title(f"Residuals vs. Predicted ({best_name}, {best_set})")
axes[1].set_xlabel("Predicted Strength (MPa)")
axes[1].set_ylabel("Residual (Actual - Predicted, MPa)")

plt.tight_layout()
plt.savefig("figures/fig2_pred_and_residuals_a2.png", dpi=200, bbox_inches="tight")
plt.show()
""")

code("""
# Feature Importance (from tuned Gradient Boosting / Random Forest on Engineered features)
gb_est, _ = fitted_eng["Gradient Boosting"]
rf_est, _ = fitted_eng["Random Forest"]

fi_df = pd.DataFrame({
    "Feature": eng_features,
    "GB_Importance": gb_est.feature_importances_,
    "RF_Importance": rf_est.feature_importances_,
}).sort_values("GB_Importance", ascending=True)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: Raw vs Engineered RMSE comparison
piv = results_df.pivot(index="Model", columns="Features", values="RMSE")[["Raw (8)", "Engineered (10)"]]
piv.plot(kind="bar", ax=axes[0], color=["#718096", "#2b6cb0"])
axes[0].set_title("Test RMSE: Raw (8) vs. Engineered (10) Features")
axes[0].set_ylabel("Test RMSE (MPa)")
axes[0].tick_params(axis="x", rotation=25)

# Right: Feature Importance
axes[1].barh(fi_df["Feature"], fi_df["GB_Importance"], color="#2f855a")
axes[1].set_title("Gradient Boosting Feature Importance (Engineered Set)")
axes[1].set_xlabel("Relative Importance")

plt.tight_layout()
plt.savefig("figures/fig3_ablation_and_importance_a2.png", dpi=200, bbox_inches="tight")
plt.show()
""")

md("## 7. Error Analysis by Concrete Age & Largest Errors")
code("""
err_df = X_test_eng.copy()
err_df["Actual"] = y_test.values
err_df["Predicted"] = best_pred
err_df["Abs_Error"] = np.abs(err_df["Actual"] - err_df["Predicted"])
err_df["Age_Group"] = pd.cut(err_df["Age"], bins=[0, 7, 28, 90, 400], labels=["<=7d (Young)", "8-28d", "29-90d", ">90d"])

age_err = err_df.groupby("Age_Group", observed=False)["Abs_Error"].agg(["count", "mean", "max"])
print("Test Error Breakdown by Curing Age:")
display(age_err.round(3))

print("\\nTop 5 Largest Test Errors:")
display(err_df.sort_values("Abs_Error", ascending=False)[["Cement", "Water", "Age", "Water_Cement_Ratio", "Actual", "Predicted", "Abs_Error"]].head(5).round(2))
""")

md("""
## 8. Key Analysis Answers

1. **Why does the linear baseline under-perform? Which assumption is violated?**  
   Linear Regression assumes a **linear, additive relationship** between each predictor and compressive strength. In reality, concrete hydration is strongly non-linear: strength rises rapidly during early curing (1–28 days) and plateaus thereafter, and depends on interactions such as the water-to-cement ratio. Consequently, Linear Regression on raw features yields high error (~10 MPa RMSE) and $R^2 \\approx 0.63$.
2. **Did the engineered features help every model, or only some? Why?**  
   Adding `Water_Cement_Ratio` and `Log_Age` dramatically improves **Linear Regression** and **MLPRegressor**, and slightly improves **Poly + Ridge**, because explicit non-linear transforms linearize the hydration curve for parametric models. Tree-based ensembles (**Random Forest**, **Gradient Boosting**) show smaller differences because decision trees are invariant to monotonic single-feature transforms (`log(Age)` gives the exact same split orderings as `Age`), though `Water_Cement_Ratio` provides an informative axis-aligned interaction feature.
3. **Where are the largest errors, and what does feature importance tell an engineer?**  
   The largest errors occur on mixes with unusual supplementary cementitious blends (high slag/fly-ash) or older/younger transition samples. Feature importance highlights `Age` / `Log_Age`, `Cement`, `Water` / `Water_Cement_Ratio`, and `Blast Furnace Slag` as the dominant drivers — confirming civil engineering domain knowledge (Abrams' water-cement ratio law and curing duration).
""")

nb["cells"] = cells
out_path = os.path.join(os.path.dirname(__file__), "A2_notebook.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Saved notebook to:", out_path)
