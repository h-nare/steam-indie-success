# Predicting Indie Game Success on Steam

**Can we predict, using only information available on launch day, whether an indie game on Steam will become successful?**

Final Machine Learning project, French University in Armenia (UFAR).
Data scraped from Steam's dynamic store, six classification models compared, and an interactive Gradio demo.

| | |
|---|---|
| **Live demo** | `https://steam-indie-success.onrender.com/?__theme=light` |
| **Project folder (Google Drive)** | `https://drive.google.com/drive/folders/1SNlHTyhTGigdWgPnjTCQ2X8XktO259Aa?usp=drive_link` |
| **Best model** | Logistic regression: test **PR-AUC 0.483** (random guessing 0.170), ROC-AUC 0.793 |

---

## Contents
1. [Problem](#1-problem)
2. [Data](#2-data)
3. [Method](#3-method)
4. [Results](#4-results)
5. [Key findings](#5-key-findings)
6. [Repository structure](#6-repository-structure)
7. [How to run](#7-how-to-run)
8. [Limitations and future work](#8-limitations-and-future-work)
9. [Ethics](#9-ethics)

---

## 1. Problem

Thousands of indie games are released on Steam every year, and most are never noticed. This project asks whether success can be predicted **on launch day**, so that developers, publishers or investors can see early which games have potential and which store-page factors go together with success.

- **Type:** supervised binary classification
- **Target:** `success = 1` if a game has **at least 50 reviews and at least 80 % positive**; sales are not public, so reviews are used as a proxy.
- **Main metric:** PR-AUC (area under the precision–recall curve), because the target is imbalanced.

## 2. Data

All data comes from public Steam pages and endpoints and was collected in December 2026.

| # | Source | Method | What it gives |
|---|---|---|---|
| 1 | Store search page | **Selenium** | Proof that the page is dynamic: rows are added by JavaScript while scrolling |
| 2 | Hidden search endpoint `/search/results/`, found with the browser's DevTools | `requests` + BeautifulSoup | Index of **75,600 indie games** (1,511 of 1,513 pages downloaded; 75,498 unique games): ID, title, release date, price, tags, developer |
| 3 | `api/appdetails` | `requests` (JSON) | Launch-day features: price, languages, platforms, genres, categories, media, descriptions |
| 4 | `IUserReviewsService/GetAppReviews` | `requests` (JSON) | Review totals, used for the target |

- **Sample:** 5,000 of the 31,070 games released between January 2020 and June 2025 (random seed 42), so every game had at least 18 months to collect reviews. The sample's share of each release year matches the full window within 1 percentage point.
- **After cleaning:** **4,993 games** (5 paid games without a US price and 2 without review totals removed), of which **880 (17.6 %)** are successful.

## 3. Method

```
Selenium proof → endpoint scraping → cleaning → EDA → feature engineering
→ time-based split → 6 models → selection on validation → one test evaluation → interpretation → Gradio app
```

- **No data leakage:** only launch-day information is used. Review counts, Metacritic scores, DLC, Steam trading cards, today's discount, achievements counts and player-voted tags (e.g. "Masterpiece") are excluded.
- **Features:** 75 in total.
  - 11 numeric: log price, log languages, full-audio languages, log screenshots, log trailers, description lengths, the developer's earlier games, required age, release month and weekday.
  - 64 binary: free, Mac, Linux, website, self-published, Q4 release, controller support, genres, Steam features and the 30 most frequent tags.
- **Time-based split** (the model must work on *future* games):

| Set | Period | Games | Successful | Rate |
|---|---|---|---|---|
| Train | 2020 – 2023 | 3,180 | 577 | 0.181 |
| Validation | 2024 H1 | 546 | 87 | 0.159 |
| Test | 2024 H2 – 2025 H1 | 1,267 | 216 | 0.170 |

- **Preprocessing pipeline:** median imputation and standard scaling for numeric features, missing values set to 0 for binary features. These steps are learned on training data only.
- **Class imbalance:** `class_weight="balanced"` where the model supports it, plus a decision threshold tuned on validation.
- **Tuning:** grid search on the random forest (8 settings), 4-fold `TimeSeriesSplit`, scored by PR-AUC. Best: maximum depth 8, minimum leaf 5, 400 trees; CV PR-AUC 0.435.

## 4. Results

### Validation comparison

| Model | PR-AUC | ROC-AUC | F1 | Train–valid gap | Fit time (s) |
|---|---|---|---|---|---|
| Neural network (MLP) | **0.405** | 0.764 | 0.239 | 0.106 | 2.02 |
| Random forest (tuned) | 0.390 | 0.771 | 0.406 | 0.135 | 1.50 |
| **Logistic regression** | 0.380 | 0.751 | **0.452** | **0.043** | 0.09 |
| Naive Bayes | 0.337 | 0.708 | 0.345 | 0.027 | 0.03 |
| k-NN (k = 25) | 0.300 | 0.692 | 0.044 | 0.092 | 0.02 |
| Decision tree | 0.298 | 0.718 | 0.410 | 0.090 | 0.04 |
| *Random guessing* | *0.159* | *0.500* | – | – | – |

![Model comparison](figures/model_comparison.png)

**Selected model: logistic regression.** Its validation PR-AUC is close to the neural network's (0.380 vs 0.405), a small difference for a validation set with 87 successful games. It overfits less than half as much (0.043 vs 0.106), trains in under 0.1 s and is directly interpretable. The choice was made on validation only; the F1-optimal threshold on validation was 0.50.

### Final test (evaluated once)

| Metric | Logistic regression | Random guessing |
|---|---|---|
| PR-AUC | **0.483** | 0.170 |
| ROC-AUC | **0.793** | 0.500 |
| Recall | 0.755 | – |
| Precision | 0.322 | – |
| F1 | 0.452 | – |

The model ranks successful games almost **3× better than chance**. Of the 216 successful test games it found **163** (three out of four); of the 506 games it flagged, 163 were successful, about twice the base rate.

![Test evaluation](figures/final_test_evaluation.png)

## 5. Key findings

![Success rate by feature](figures/bivariate_rates.png)

- **Languages:** the success rate rises steadily from 11 % (1 language) to 36 % (11+ languages).
- **Price:** games under $5 succeed least (about 10 %); $10–20 games succeed most (about 34 %); free games do well (about 28 %).
- **Experience:** first games succeed 14 % of the time, while developers with 1–5 earlier games succeed about 33 % of the time.
- **Genres:** Free to Play games succeed most often (29 %); Early Access (11 %) and Massively Multiplayer (10 %) least.
- **Platforms:** self-published games succeed 14 % of the time without a macOS version and 27 % with one.
- **Most important features for the model** (permutation importance on test): free-to-play, number of languages, price, Steam Cloud, Steam Achievements, fully voiced languages, macOS version.
- **Direction of effects** (logistic regression coefficients):
  - Free-to-play, Steam Achievements, Steam Cloud, Mac support and online PvP raise the odds.
  - **In-app purchases** lower them the most, followed by Early Access, MMO and crowded genres such as 3D action-adventure.

![Logistic regression coefficients](figures/logreg_coefficients.png)

> **In short:** successful indie games tend to be *accessible* (free, many languages, several platforms), *polished* (achievements, cloud saves) and *fairly monetised* (no in-app purchases). These are associations, not proven causes, and much of success (quality, marketing, luck) is not visible on a store page.

## 6. Repository structure

```
├── 01_data_collection.ipynb   # Selenium proof, endpoint scraping, details and reviews APIs (slow, run once)
├── 02_cleaning_Eda.ipynb      # cleaning log, target, feature engineering, outliers, EDA
├── 03_Modelling.ipynb         # split, pipelines, 6 models, tuning, evaluation, interpretation
├── 04_demo_app.ipynb          # starts the Gradio app (e.g. in Google Colab)
├── app.py                     # Gradio demo app
├── requirements.txt
├── data/
│   ├── games_raw.csv          # merged raw data (notebook 01)
│   ├── games_clean.csv        # cleaned data (notebook 02)
│   ├── cleaning_log.csv
│   ├── model_comparison.csv
│   └── raw/
│       ├── search_index_raw.csv   # full indie search index (used for developer history)
│       └── tag_names.json
├── figures/                   # all plots from notebooks 02 and 03
└── model/
    ├── final_model.joblib     # trained pipeline
    └── model_meta.json        # features, threshold, test scores
```

The ~11,500 raw JSON responses (`data/raw/search_pages`, `details`, `reviews`) are not included because of their number. Notebook 01 recreates them.

## 7. How to run

### Locally
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```
Then run **02 → 03**; the data is already included. Start the demo with:
```bash
python app.py                      # opens http://127.0.0.1:7860
```
Running **01** again re-collects everything from Steam. It takes about 5–6 hours because requests are throttled, but it can be stopped and resumed at any time.

### Google Colab
Upload the folder to **My Drive** as `final_project`, open a notebook with Colab and run it. Its first cell connects Google Drive and opens the project folder.

## 8. Limitations and future work

**Limitations**
- Scraping logged out hides adult-content games (sampling bias); only games that support English are included.
- Store pages were collected in December 2026, not on each game's launch day.
- Reviews are a proxy for success; sales are not public.
- The fixed success threshold creates near-misses: some well-liked games have just under 50 reviews.
- A few games list over 100 languages, which may inflate the language feature.

**Future work**
- Collect store pages on launch day.
- Add pre-launch signals (wishlists, followers, trailer views).
- Predict the number of reviews directly (regression).

## 9. Ethics

- Only public data was collected.
- Requests were throttled (1–1.5 s pauses) to respect Steam's rate limits.
- No personal data is stored: individual reviews contain reviewers' Steam IDs, so only aggregate review totals were kept.
- Steam data belongs to Valve and the respective developers; it is used here for education only.

---

**Author:** `Nare Hakobyan`,
**Supervisors:** `PhD Varazdat Avetisyan, PhD Varuzhan Baghdasaryan`
French University in Armenia, 2026
**Tools:** Python, Selenium, requests, BeautifulSoup, pandas, scikit-learn, matplotlib, seaborn, Gradio
