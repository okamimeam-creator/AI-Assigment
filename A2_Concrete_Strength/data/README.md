# Task A2 Dataset — Concrete Compressive Strength

## Dataset Overview
- **Name:** Concrete Compressive Strength Dataset
- **Source:** UCI Machine Learning Repository (Dataset ID: 165) / OpenML (Data ID: 4353)
- **URL:** https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength
- **Citation:** I-Cheng Yeh, "Modeling of strength of high-performance concrete using artificial neural networks," *Cement and Concrete Research*, Vol. 28, No. 12, pp. 1797–1808, 1998.
- **Licence:** CC BY 4.0 (UCI Machine Learning Repository)
- **Size:** 1,030 samples × 8 numeric input features (`Cement`, `Blast Furnace Slag`, `Fly Ash`, `Water`, `Superplasticizer`, `Coarse Aggregate`, `Fine Aggregate` in $\text{kg/m}^3$, plus `Age` in days); continuous target: `Concrete compressive strength` in MPa (approx. 2.33–82.60 MPa, 0 missing values).

## How to Load / Download
The notebook loads the dataset directly via `scikit-learn`'s `fetch_openml(data_id=4353)` (no manual download required):

```python
from sklearn.datasets import fetch_openml

bunch = fetch_openml(data_id=4353, as_frame=True, parser="auto")
df = bunch.frame
```

Alternatively, via `ucimlrepo`:
```python
from ucimlrepo import fetch_ucirepo

concrete = fetch_ucirepo(id=165)
X = concrete.data.features
y = concrete.data.targets
```
