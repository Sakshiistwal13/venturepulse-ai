import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="VenturePulse AI — India Startup Intelligence",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM CSS ---
st.markdown(
    """
<style>
  .stApp { background-color: #F1F5F9; }
  .hero-banner {
    background: linear-gradient(90deg, #0F172A 0%, #1E293B 100%);
    padding: 16px 24px;
    border-radius: 12px;
    color: white;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 18px;
  }
  .hero-title { font-size: 22px; font-weight: 800; margin: 0; }
  .hero-sub { font-size: 12.5px; color: #94A3B8; margin-top: 2px; }
  .hero-pill {
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(16, 185, 129, 0.4);
    color: #6EE7B7;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
  }
  .kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 16px 18px;
    box-shadow: 0 1px 3px rgba(15,23,42,0.05);
    min-height: 132px;
  }
  .kpi-green { border-top: 4px solid #10B981; }
  .kpi-blue  { border-top: 4px solid #3B82F6; }
  .kpi-indigo{ border-top: 4px solid #6366F1; }
  .kpi-amber { border-top: 4px solid #F59E0B; }
  .kpi-label { font-size: 12px; font-weight: 600; color: #64748B; margin-bottom: 6px; }
  .kpi-val   { font-size: 24px; font-weight: 800; color: #0F172A; margin-bottom: 6px; }
  .kpi-sub   { font-size: 12px; color: #475569; line-height: 1.4; }
</style>
""",
    unsafe_allow_html=True,
)


# --- LOAD ARTIFACTS ONCE (< 0.5s) ---
@st.cache_resource
def load_artifacts():
  df_all = pd.read_parquet("artifacts/df_all.parquet")
  sat_niche = pd.read_parquet("artifacts/sat_niche.parquet")
  scorecard = pd.read_csv("artifacts/scorecard.csv")
  bundle = joblib.load("artifacts/venturepulse_models.joblib")

  knn_pool = df_all.copy()
  knn_pool["has_amount"] = knn_pool["amount_usd"].notna()
  knn_pool["log_amount_filled"] = np.log1p(
      knn_pool["amount_usd"].fillna(
          knn_pool.groupby("stage_clean")["amount_usd"].transform("median")
      )
  ).fillna(np.log1p(1_000_000))
  return df_all, sat_niche, scorecard, bundle, knn_pool


df_all, sat_niche, scorecard, bundle, knn_pool = load_artifacts()
models = bundle["models"]
X_train_cols = bundle["X_train_cols"]
train_residuals = bundle["train_residuals"]


# --- HELPER FUNCTIONS ---
def get_same_stage_peers(i_clus, c_hub, s_clean, target_ask_usd, top_n=5):
  exact = knn_pool[
      (knn_pool["industry_cluster"] == i_clus)
      & (knn_pool["city_clean"] == c_hub)
      & (knn_pool["stage_clean"] == s_clean)
  ].copy()
  scope = f"Exact Match ({c_hub} • {i_clus} • {s_clean})"
  if len(exact) < 3:
    exact = knn_pool[
        (knn_pool["industry_cluster"] == i_clus)
        & (knn_pool["stage_clean"] == s_clean)
    ].copy()
    scope = f"All-India Stage Peers ({i_clus} • {s_clean})"
  if exact.empty:
    return pd.DataFrame(), "No direct peers found"

  exact["ask_distance"] = np.abs(
      exact["log_amount_filled"] - np.log1p(target_ask_usd)
  )
  peers = (
      exact.sort_values(
          ["has_amount", "ask_distance", "year"], ascending=[False, True, False]
      )
      .drop_duplicates(subset=["startup_key"])
      .head(top_n)
  )
  out = peers[[
      "startup",
      "city_clean",
      "stage_clean",
      "year",
      "amount_usd",
      "investor_name",
  ]].copy()
  out["amount_usd"] = out["amount_usd"].apply(
      lambda x: f"${x:,.0f}" if pd.notna(x) else "Undisclosed"
  )
  out.columns = ["Startup", "City", "Stage", "Year", "Amount Raised", "Investor"]
  return out, scope


def get_recommended_investors(i_clus, c_hub, s_clean, target_ask_usd, top_n=5):
  inv_pool = knn_pool[
      (knn_pool["industry_cluster"] == i_clus)
      & (knn_pool["stage_clean"] == s_clean)
      & (~knn_pool["investor_name"].isin(["Undisclosed", "nan", ""]))
      & (knn_pool["investor_name"].notna())
  ].copy()
  if inv_pool.empty:
    inv_pool = knn_pool[
        (knn_pool["industry_cluster"] == i_clus)
        & (~knn_pool["investor_name"].isin(["Undisclosed", "nan", ""]))
        & (knn_pool["investor_name"].notna())
    ].copy()
  if inv_pool.empty:
    return pd.DataFrame()

  inv_pool["investor_list"] = inv_pool["investor_name"].str.split(",")
  exp = inv_pool.explode("investor_list")
  exp["investor_clean"] = exp["investor_list"].str.strip()
  exp = exp[
      ~exp["investor_clean"].isin(["", "Undisclosed", "N/A", "nan"])
      & ~exp["investor_clean"]
      .str.lower()
      .str.contains("not publicly|undisclosed|unnamed", na=False)
  ]
  exp["ticket_diff"] = np.abs(
      exp["log_amount_filled"] - np.log1p(target_ask_usd)
  )
  exp["city_bonus"] = (exp["city_clean"] == c_hub).astype(int)

  ranked = (
      exp.groupby("investor_clean")
      .agg(
          deals=("startup_key", "nunique"),
          local_deals=("city_bonus", "sum"),
          med_check=("amount_usd", "median"),
          avg_diff=("ticket_diff", "mean"),
      )
      .reset_index()
  )
  ranked["fit"] = (
      ranked["deals"] * 2.0 + ranked["local_deals"] * 1.0 - ranked["avg_diff"]
  )
  top = ranked.sort_values("fit", ascending=False).head(top_n)
  top["Typical Check"] = top["med_check"].apply(
      lambda x: f"${x:,.0f}" if pd.notna(x) else "Undisclosed"
  )
  out = top[["investor_clean", "deals", "local_deals", "Typical Check"]].copy()
  out.columns = [
      "Recommended Investor",
      "Matching Deals",
      f"Deals in {c_hub}",
      "Typical Check",
  ]
  return out


# --- HEADER BANNER ---
st.markdown(
    """
<div class="hero-banner">
  <div>
    <div class="hero-title">🚀 VenturePulse AI — India Startup Intelligence</div>
    <div class="hero-sub">Quantile Valuation • DPIIT Market Saturation • K-Means Clusters • KNN Peer & Investor Recommender</div>
  </div>
  <div class="hero-pill">● 9,327 Funded Deals + 250,034 DPIIT Startups</div>
</div>
""",
    unsafe_allow_html=True,
)

# --- SIDEBAR (USER INPUTS) ---
st.sidebar.header("Startup Pitch Inputs")
industry = st.sidebar.selectbox("Industry Vertical", bundle["industries"])
city = st.sidebar.selectbox("City / Hub", bundle["cities"])
stage = st.sidebar.selectbox(
    "Funding Stage",
    ["Pre-Seed", "Seed", "Pre-Series A", "Series A", "Series B", "Series C+"],
)
target_ask_usd = st.sidebar.slider(
    "Target Funding Ask ($ USD)",
    min_value=50_000,
    max_value=25_000_000,
    value=1_000_000,
    step=50_000,
    format="$%d",
)
year = st.sidebar.selectbox("Target Raise Year", [2026, 2025, 2024], index=0)

st.sidebar.markdown("---")
st.sidebar.markdown("**Connected Data Stack**")
st.sidebar.caption(
    "• Sudalraj + Fliarbi + Pratham (9,327 deals)\n• Dataful DPIIT Registry"
    " (250,034 startups)"
)

# --- RUN LIVE PREDICTION ---
match = sat_niche[
    (sat_niche["city_clean"] == city)
    & (sat_niche["industry_cluster"] == industry)
]
if len(match):
  m = match.iloc[0]
  rate = float(m["funded_rate_pct"])
  sat_label = str(m["saturation_level"])
  cluster_name = str(m.get("cluster_name", "Market Cluster"))
  dpiit_n = int(m["dpiit_count"])
  funded_n = int(m["funded_companies"])
  total_fund = float(m["total_funding_usd"])
else:
  rate = float(sat_niche["funded_rate_pct"].median())
  sat_label, cluster_name = "Moderate Saturation", "General Niche"
  dpiit_n, funded_n, total_fund = 0, 0, 0.0

row = pd.DataFrame([{
    "industry_cluster": industry,
    "city_clean": city,
    "stage_clean": stage,
    "year": year,
    "funded_rate_pct": rate,
}])
row_X = pd.get_dummies(row).reindex(columns=X_train_cols, fill_value=0)
low, mid, high = sorted(
    [float(np.expm1(models[q].predict(row_X)[0])) for q in [0.25, 0.50, 0.75]]
)
approval_prob = float(
    np.mean(train_residuals >= (np.log1p(target_ask_usd) - np.log1p(mid))) * 100
)

if target_ask_usd < low:
  verdict, v_color = "Undervalued (< P25)", "#059669"
elif target_ask_usd <= high:
  verdict, v_color = "Recommended Band (Optimal)", "#2563EB"
else:
  verdict, v_color = "Overask (> P75)", "#DC2626"

# --- TOP NAVIGATION TABS ---
tab1, tab2 = st.tabs([
    "1. Live Startup Evaluator & Recommender",
    "2. Model Validation, P-Tests & India EDA",
])

with tab1:
  c1, c2, c3, c4 = st.columns(4)
  with c1:
    st.markdown(
        f"""<div class="kpi-card kpi-green">
          <div class="kpi-label">ASK VERDICT & APPROVAL ODDS</div>
          <div class="kpi-val">{approval_prob:.1f}%</div>
          <div class="kpi-sub"><b style="color:{v_color};">{verdict}</b><br/>Target Ask: <b>${target_ask_usd:,.0f}</b></div>
        </div>""",
        unsafe_allow_html=True,
    )
  with c2:
    st.markdown(
        f"""<div class="kpi-card kpi-blue">
          <div class="kpi-label">RECOMMENDED MEDIAN (P50)</div>
          <div class="kpi-val">${mid:,.0f}</div>
          <div class="kpi-sub">Band (P25–P75): <b>${low:,.0f} – ${high:,.0f}</b><br/>Post-Money (15–25%): ${mid/0.25:,.0f} – ${mid/0.15:,.0f}</div>
        </div>""",
        unsafe_allow_html=True,
    )
  with c3:
    st.markdown(
        f"""<div class="kpi-card kpi-indigo">
          <div class="kpi-label">MARKET SATURATION & FUNDING</div>
          <div class="kpi-val">{rate:.1f}%</div>
          <div class="kpi-sub"><b>{sat_label}</b><br/>{dpiit_n:,} DPIIT → {funded_n:,} Funded (<b>${total_fund/1e6:,.1f}M</b>)</div>
        </div>""",
        unsafe_allow_html=True,
    )
  with c4:
    st.markdown(
        f"""<div class="kpi-card kpi-amber">
          <div class="kpi-label">K-MEANS MARKET SEGMENT</div>
          <div class="kpi-val" style="font-size:18px;margin-top:6px;">{cluster_name}</div>
          <div class="kpi-sub">Niche: <b>{city} • {industry}</b><br/>Stage: <b>{stage} ({year})</b></div>
        </div>""",
        unsafe_allow_html=True,
    )

  st.write("")

  col_left, col_right = st.columns([1.3, 1.0])
  with col_left:
    st.subheader("K-Means Market Segmentation (DPIIT Startups vs. Funded Rate)")
    fig = px.scatter(
        sat_niche,
        x="dpiit_count",
        y="funded_rate_pct",
        color="cluster_name",
        size="total_funding_usd",
        hover_name="industry_cluster",
        hover_data=["city_clean", "funded_companies", "total_funding_usd"],
        log_x=True,
        labels={
            "dpiit_count": "Registered DPIIT Startups (Log)",
            "funded_rate_pct": "Funded Rate (%)",
        },
        height=390,
    )
    if len(match):
      fig.add_trace(
          go.Scatter(
              x=[dpiit_n],
              y=[rate],
              mode="markers+text",
              marker=dict(
                  size=18,
                  color="#EF4444",
                  symbol="star",
                  line=dict(width=2, color="white"),
              ),
              text=["YOU ARE HERE"],
              textposition="top center",
              name="Selected Niche",
          )
      )
    fig.update_layout(margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(
        fig, use_container_width=True, config={"displayModeBar": False}
    )

  with col_right:
    st.subheader("Model Validation & Statistical P-Tests")
    st.dataframe(scorecard, use_container_width=True, hide_index=True)
    st.info(
        "**Key Validation Findings (Unseen Data):**\n"
        "- **Ask Verdict Calibration:** 26.0% Undervalued / 48.0% Optimal /"
        " 26.0% Overask (Ideal: 25/50/25)\n"
        "- **Kruskal-Wallis Stage P-Test:** `p < 0.0001` (Statistically"
        " Significant)\n"
        "- **2024–2026 Temporal Holdout (Time-Decay):** **52.9%** Median Error"
        " | **52.2%** Coverage"
    )

  p_col, i_col = st.columns(2)
  with p_col:
    peers_df, scope = get_same_stage_peers(
        industry, city, stage, target_ask_usd
    )
    st.subheader(f"Top Same-Stage Peers ({scope})")
    st.dataframe(peers_df, use_container_width=True, hide_index=True)

  with i_col:
    inv_df = get_recommended_investors(industry, city, stage, target_ask_usd)
    st.subheader(f"Recommended Investors for ${target_ask_usd:,.0f} Ask")
    st.dataframe(inv_df, use_container_width=True, hide_index=True)

with tab2:
  st.subheader("India Venture Ecosystem Overview (All 9,327 Deals)")
  c_a, c_b = st.columns(2)
  with c_a:
    city_counts = df_all["city_clean"].value_counts().reset_index()
    city_counts.columns = ["City", "Funded Deals"]
    st.plotly_chart(
        px.bar(
            city_counts,
            x="City",
            y="Funded Deals",
            title="Funded Deals by Indian City Hub",
        ),
        use_container_width=True,
    )
  with c_b:
    ind_counts = df_all["industry_cluster"].value_counts().reset_index()
    ind_counts.columns = ["Industry", "Funded Deals"]
    st.plotly_chart(
        px.bar(
            ind_counts,
            x="Funded Deals",
            y="Industry",
            orientation="h",
            title="Funded Deals by Sector",
        ),
        use_container_width=True,
    )