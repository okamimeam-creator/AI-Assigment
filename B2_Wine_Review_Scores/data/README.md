# Task B2 Dataset — Wine Reviews (WineEnthusiast)

## Dataset Overview
- **Name:** Wine Reviews (WineEnthusiast) — `winemag-data-130k-v2.csv`
- **Source:** Kaggle (`zynicide/wine-reviews`), also mirrored via TidyTuesday (`rfordatascience/tidytuesday`, 2019-05-28)
- **URL:** https://www.kaggle.com/datasets/zynicide/wine-reviews
- **Size:** 129,971 raw reviews × 14 columns (≈ 119,988 unique reviews after exact de-duplication); target: `points` (80–100).

## How to Load / Download
The notebook automatically downloads `winemag-data-130k-v2.csv` to `data/winemag-data-130k-v2.csv` (which is ignored by `.gitignore`) from the public TidyTuesday GitHub mirror if not already present locally.

Alternatively, via Kaggle CLI:
```bash
kaggle datasets download -d zynicide/wine-reviews --unzip -p data/
```
