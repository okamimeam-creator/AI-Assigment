# Task A3 Dataset — Dry Bean Dataset

## Dataset Overview
- **Name:** Dry Bean Dataset
- **Source:** UCI Machine Learning Repository (Dataset ID: 602)
- **URL:** https://archive.ics.uci.edu/dataset/602/dry+bean+dataset
- **Citation:** M. Koklu and I. A. Ozkan, "Multiclass classification of dry beans using computer vision and machine learning techniques," *Computers and Electronics in Agriculture*, Vol. 174, 105507, 2020.
- **Licence:** CC BY 4.0 (UCI Machine Learning Repository)
- **Size:** 13,611 samples × 16 numeric shape features (12 dimensional features + 4 shape factors); 7 imbalanced classes (`Dermason`: 3,546, `Sira`: 2,636, `Seker`: 2,027, `Horoz`: 1,928, `Cali`: 1,630, `Barbunya`: 1,322, `Bombay`: 522; 0 missing values).

## How to Load / Download
The notebook downloads the official UCI zip archive (`https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip`) into memory and parses `DryBeanDataset/Dry_Bean_Dataset.arff` using `scipy.io.arff.loadarff` (no manual download required, and raw data files are not committed to GitHub).

Alternatively, via `ucimlrepo`:
```python
from ucimlrepo import fetch_ucirepo

dry_bean = fetch_ucirepo(id=602)
X = dry_bean.data.features
y = dry_bean.data.targets
```
