# B3 — Fake News Detection: Data Directory

## Dataset: ISOT Fake News Dataset

**Source:** University of Victoria Information Security and Object Technology (ISOT) Research Lab  
**URL:** https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/  
**Public mirror used in notebook:** Raw CSV from Clément Bisaillon's Kaggle dataset via GitHub raw URL  
(e.g., `https://raw.githubusercontent.com/joolsa/fake_real_news_dataset/master/fake_or_real_news.csv`)  

## Dataset Description

| Field | Value |
|:---|:---|
| Task | Binary text classification: Real (0) vs Fake (1) news articles |
| Samples | ~20,800 labelled news articles |
| Features | `title`, `text`, `subject`, `date` → concatenated text + metadata features |
| Target | `label` — REAL (0) or FAKE (1) |
| Licence | For academic research use |
| Missing values | None in label column; some empty text fields treated as empty strings |

## Files in This Directory

> **Note:** Data files are excluded from version control via `.gitignore`.  
> Run the notebook (`B3_notebook.ipynb`) to download the data automatically from the public mirror.

- `fake_or_real_news.csv` — downloaded automatically by notebook (not committed)

## How to Obtain the Data

The notebook automatically downloads the dataset:
```python
import urllib.request
url = "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"
urllib.request.urlretrieve(url, "data/fake_or_real_news.csv")
```

If the mirror is unavailable, download `Fake.csv` and `True.csv` from the ISOT lab page and place them in `data/`.
