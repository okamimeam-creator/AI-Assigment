# Task A1 Dataset — Breast Cancer Wisconsin (Diagnostic)

## Dataset Overview
- **Name:** Breast Cancer Wisconsin (Diagnostic) Dataset
- **Source:** UCI Machine Learning Repository (Dataset ID: 17)
- **URL:** https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- **Citation:** W. N. Street, W. H. Wolberg, and O. L. Mangasarian, "Nuclear feature extraction for breast tumor diagnosis," *IS&T/SPIE International Symposium on Electronic Imaging*, 1993.
- **Licence:** CC BY 4.0 (UCI Machine Learning Repository)
- **Size:** 569 samples × 30 numeric real-valued features; binary target: 212 malignant, 357 benign (0 missing values).

## How to Load / Download
No manual download is required because `scikit-learn` bundles the dataset directly:

```python
from sklearn.datasets import load_breast_cancer

bunch = load_breast_cancer(as_frame=True)
X = bunch.data
# Map malignant=1 (positive class) and benign=0 (negative class)
y = (bunch.target == 0).astype(int)
```

Alternatively, via `ucimlrepo`:
```python
from ucimlrepo import fetch_ucirepo
dataset = fetch_ucirepo(id=17)
X = dataset.data.features
y = dataset.data.targets
```
