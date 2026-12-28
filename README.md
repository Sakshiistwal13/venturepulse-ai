# 🚀 VenturePulse AI — India Startup Fundraising Intelligence

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://venturepulse-ai.streamlit.app/)

**VenturePulse AI** is an end-to-end Business Analytics, Predictive Machine Learning, and Recommendation platform that helps early-stage Indian founders benchmark fundraising asks, evaluate local VC density against official DPIIT registrations, and discover matching peers and active investors.

🔗 **Live Interactive App:** [https://venturepulse-ai.streamlit.app/](https://venturepulse-ai.streamlit.app/)

---

## 🎯 What Problem It Solves
Early-stage founders often price rounds on gut feel—**overasking** (triggering instant rejections), **underasking** (causing avoidable dilution), or **cold-pitching** mismatched investors. Public VC datasets only log funded winners and miss unregistered competition. VenturePulse AI solves this by combining **12 years of verified Indian VC deals** with **official Government of India DPIIT startup registrations**.

---

## 📊 Verified 4-Source Data Architecture
| Source | Coverage | Role in VenturePulse AI |
| :--- | :--- | :--- |
| **Sudalraj** (Kaggle / Trak.in) | 2015–2020 (3,044 rows) | Early ecosystem volume, granular sub-verticals & angel lists |
| **Fliarbi** (Hugging Face) | 2015–2026 (5,006 rows) | 12-year news-verified USD spine & syndicate `investor_count` |
| **Pratham** (GitHub Tracker) | 2024–2026 (2,077 rows) | High-frequency post-correction deal volume |
| **Dataful DPIIT Registry** | FY17–FY27 (250,034 rows) | **232,856 approved startups** used as the unfunded market denominator |

* **Deduplicated Deal Pool:** **9,074 unique deals** (after cross-source deduplication on `startup_key + year + stage_clean`) used for VC Density & KNN matching.
* **Clean VC Regression Track:** **4,200 disclosed VC equity rounds** (`$10K–$100M`, `Pre-Seed` to `Series C+`).

---

## 🧠 Models & Statistical Validation
1. **5-Quantile Gradient Boosting (`P10, P25, P50, P75, P90`):**
   * Trained on `log1p(amount_usd)` with exponential time-decay weights (`exp(-0.12 * age)`), `GroupShuffleSplit` by startup (zero company leakage), and stage-median `investor_count` imputation.
   * Outputs realistic **P25–P75 Raise Bands**, **15%–25% Dilution Post-Money Valuation**, and stage-calibrated **Market Clearance Odds** (`Undervalued` / `Recommended Band` / `Overask`).
   * **Statistically Beats Linear Regression:** `R² = 0.622` vs. `0.605`, `MdAPE = 55.4%` vs. `57.8%` (**Wilcoxon `p = 0.0165`**).
   * **Forward Temporal Holdout (Trained `<=2023`, Tested `2024–2026`, `n=1,599`):** **`53.7%` MdAPE**, **`48.2%` P25–P75 Coverage**.
   * **Stage Variance Proof:** Kruskal-Wallis (`p < 0.0001`) & Levene's test across stages (`p = 0.0020`), justifying stage-specific calibration.
2. **Market Segmentation (`K-Means`, `K = 4`):**
   * Clusters `(City × Industry)` niches across DPIIT registrations, unique funded rate (`max 37.54%`), total funding, and median check size (`Silhouette = 0.280`, `Davies-Bouldin = 1.109` at `K = 4`).
3. **Peer & Investor Recommender (`KNN`):**
   * Searches all **9,074 deals**—achieving **`73.1%` exact `(City × Industry × Stage)` peer match** (`0.199` median log-ticket distance) and ranking active investors by deal count, local hub presence, and ticket-size fit.

---

## 🖥️ Dashboard Structure (`app.py` + `dashboard.py`)
* **Tab 1 — Round Simulator:** Enter startup profile (or parse a pitch) for P25–P75 raise bands, Market Clearance Odds, What-If counterfactual lift, top same-stage peers, and recommended investors.
* **Tab 2 — India Market EDA:** Explore 2015–2026 funding cycles, city/sector spreads, and the K-Means VC Density map.
* **Tab 3 — Model Validation Hub:** Inspect the live holdout scorecard, stage/sector error diagnostics, and statistical p-tests.

---

## 📁 Repository Structure
```text
venturepulse-ai/
├── app.py                        # Streamlit entry point (Upgraded + Classic view)
├── dashboard.py                  # 3-tab VenturePulse AI dashboard & inference engine
├── requirements.txt              # Python dependencies
├── df_all.parquet                # 9,074 deduplicated Indian VC deals
├── sat_niche.parquet             # DPIIT x VC Density & K-Means market segments
├── scorecard.csv                 # Validation set model scorecard
└── venturepulse_models.joblib    # Trained 5-quantile GBR models & stage weights
```

---

## ▶️ Run Locally
```bash
git clone https://github.com/Sakshiistwal13/venturepulse-ai.git
cd venturepulse-ai
pip install -r requirements.txt
streamlit run app.py
```

---

## 👥 Capstone Team 17 (TalentSprint Data Analytics)
**Sakshi Istwal** · **Bhagyashree Patil** · **Moonmoon Samal** · **Vaishnavi Shukla**
