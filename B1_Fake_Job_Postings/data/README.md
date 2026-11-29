# Task B1 Dataset — Real or Fake Job Posting Prediction (EMSCAD)

## Dataset Overview
- **Name:** Employment Scam Aegean Dataset (EMSCAD) — *Real or Fake Job Posting Prediction*
- **Kaggle Source:** `shivamb/real-or-fake-fake-jobposting-prediction`  
  URL: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
- **Original Source:** Laboratory of Information & Communication Systems Security, University of the Aegean (Samos, Greece).
- **Citation:** S. Vidros, C. Kolias, G. Kambourakis, and L. Akoglu, "Automatic detection of online recruitment frauds: Characteristics, methods, and a public dataset," *Future Internet*, vol. 9, no. 1, p. 6, 2017.
- **Licence:** CC0: Public Domain (Kaggle mirror).
- **Size & Shape:** 17,880 job postings × 18 columns (`job_id` + 17 input features + `fraudulent` binary target: 866 fraudulent / 4.84%, 17,014 real / 95.16%).

## How to Download
1. Using the Kaggle CLI (requires `~/.kaggle/kaggle.json`):
   ```bash
   kaggle datasets download -d shivamb/real-or-fake-fake-jobposting-prediction --unzip -p data/
   ```
2. Or download `fake_job_postings.csv` directly into `B1_Fake_Job_Postings/data/fake_job_postings.csv` from Kaggle or the public Hugging Face mirror (`victor/real-or-fake-fake-jobposting-prediction`).

*(Per assignment rules, the 50 MB CSV file is excluded from Git tracking via `.gitignore`.)*
