# 🚀 VenturePulse AI — India Startup Intelligence

**VenturePulse AI** is an end-to-end Business Analytics, Predictive Machine Learning, and Recommendation System for evaluating Indian startup fundraising asks, market saturation, and investor fit.

## 📊 Data Architecture
- **3 Verified Indian VC Funding Trackers (2015–2026):** Sudalraj (Kaggle), Fliarbi (Hugging Face), and Pratham (GitHub) combined into **9,327 funded deals** (**4,228** clean disclosed VC equity rounds from $10K–$100M).
- **Government of India DPIIT Registry (Dataful):** **250,034** approved Indian startups used as the market denominator to measure true sector-and-city saturation without survivorship bias.

## 🧠 Models & Methodology
- **Market Saturation & Intelligence:** Unique funded startups divided by DPIIT registrations per `(City × Industry)` niche, plus total funding raised (`$`).
- **Unsupervised Clustering (`K-Means`, `K = 4`):** Segments 77 `(City × Industry)` niches into *Tier-1 Powerhouse Hubs*, *High-Activity / Competitive*, *Moderate / Steady*, and *Emerging / Untapped* using the Elbow Method.
- **Quantile Regression (`GradientBoostingRegressor` P25 / P50 / P75):** Predicts realistic funding bands, Post-Money Valuation (15–25% dilution), and **Ask Verdict** (`Undervalued` / `Recommended Band` / `Overask`).
  - *Validation Calibration:* **26.0% / 48.0% / 26.0%** (ideal: 25/50/25)
  - *2024–2026 Temporal Holdout (with Time-Decay):* **52.9%** Median Error, **52.2%** Interval Coverage
  - *Statistical Significance:* Kruskal-Wallis Stage P-Test (`p < 0.0001`)
- **Peer & Investor Recommender (`KNN`):** Surfaces top same-stage peers in the exact `(City, Industry, Stage)` and ranks recommended investors matched to the target funding ask.

## 🛠️ Tech Stack
`Python` • `Streamlit` • `Plotly` • `Scikit-Learn` • `Pandas` • `SciPy`

## ▶️ Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://venturepulse-ai.streamlit.app/)

**Live Public Dashboard:** [https://venturepulse-ai.streamlit.app/](https://venturepulse-ai.streamlit.app/)
