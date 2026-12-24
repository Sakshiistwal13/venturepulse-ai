"""VenturePulse AI — Streamlit Entry Point.

Preserves both:
  1. Upgraded 3-Tab VenturePulse Dashboard (default, via dashboard.py)
  2. Original 2-Tab Classic View (preserved from the original app.py)

Switchable cleanly from the sidebar while sharing one st.set_page_config()
and unified cross-version artifact loading from the repository root.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard import (
    ST_FULL_WIDTH,
    VC_STAGES,
    get_recommended_investors,
    get_same_stage_peers,
    init_workspace,
    predict_round,
    render_upgraded_dashboard,
)

st.set_page_config(
    page_title="VenturePulse · India Startup Funding Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_classic_view(bundle, df_all, sat_niche, scorecard, knn_pool):
    """Original 2-tab VenturePulse Classic View (preserved with safe repo-root loading)."""
    st.markdown(
        """
<style>
  .stApp { background-color: #F1F5F9; }
  .hero-banner {
    background: linear-gradient(90deg, #0F172A 0%, #1E293B 100%);
    padding: 16px 24px; border-radius: 12px; color: white;
    display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px;
  }
  .hero-title { font-size: 22px; font-weight: 800; margin: 0; }
  .hero-sub { font-size: 12.5px; color: #94A3B8; margin-top: 2px; }
  .kpi-card {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
    padding: 16px 18px; box-shadow: 0 1px 3px rgba(15,23,42,0.05); min-height: 132px;
  }
  .kpi-green { border-top: 4px solid #10B981; }
  .kpi-blue  { border-top: 4px solid #3B82F6; }
  .kpi-indigo{ border-top: 4px solid #6366F1; }
  .kpi-amber { border-top: 4px solid #F59E0B; }
  .kpi-label { font-size: 12px; font-weight: 600; color: #64748B; margin-bottom: 6px; }
  .kpi-val   { font-size: 24px; font-weight: 800; color: #0F172A; margin-bottom: 6px; }
  .kpi-sub   { font-size: 12px; color: #475569; line-height: 1.4; }
</style>
<div class="hero-banner">
  <div>
    <div class="hero-title">VenturePulse — India Startup Intelligence (Classic View)</div>
    <div class="hero-sub">Quantile Valuation • DPIIT Market Saturation • K-Means Clusters • KNN Peer & Investor Recommender</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("---")
    st.sidebar.header("Startup Pitch Inputs")
    industry = st.sidebar.selectbox("Industry Vertical", bundle["industries"], key="classic_ind")
    city = st.sidebar.selectbox("City / Hub", bundle["cities"], key="classic_city")
    stage = st.sidebar.selectbox("Funding Stage", VC_STAGES, key="classic_stage")
    target_ask_usd = st.sidebar.slider(
        "Target Funding Ask ($ USD)",
        min_value=50_000,
        max_value=25_000_000,
        value=1_000_000,
        step=50_000,
        format="$%d",
        key="classic_ask",
    )

    res = predict_round(bundle, sat_niche, knn_pool, industry, city, stage, float(target_ask_usd), year=2026)
    v_color = "#059669" if res["verdict_tone"] == "mint" else ("#2563EB" if res["verdict_tone"] == "brand" else "#DC2626")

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
                  <div class="kpi-val">{res['approval_prob']:.1f}%</div>
                  <div class="kpi-sub"><b style="color:{v_color};">{res['verdict']}</b><br/>Target Ask: <b>${target_ask_usd:,.0f}</b></div>
                </div>""",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""<div class="kpi-card kpi-blue">
                  <div class="kpi-label">RECOMMENDED MEDIAN (P50)</div>
                  <div class="kpi-val">${res['mid']:,.0f}</div>
                  <div class="kpi-sub">Band (P25–P75): <b>${res['low']:,.0f} – ${res['high']:,.0f}</b><br/>Post-Money (15–25%): ${res['val_low']:,.0f} – ${res['val_high']:,.0f}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""<div class="kpi-card kpi-indigo">
                  <div class="kpi-label">MARKET SATURATION & FUNDING</div>
                  <div class="kpi-val">{res['rate']:.1f}%</div>
                  <div class="kpi-sub"><b>{res['sat_label']}</b><br/>{res['dpiit_n']:,} DPIIT → {res['funded_n']:,} Funded (<b>${res['total_fund']/1e6:,.1f}M</b>)</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown(
                f"""<div class="kpi-card kpi-amber">
                  <div class="kpi-label">K-MEANS MARKET SEGMENT</div>
                  <div class="kpi-val" style="font-size:18px;margin-top:6px;">{res['cluster_name']}</div>
                  <div class="kpi-sub">Niche: <b>{city} • {industry}</b><br/>Stage: <b>{stage} (2026)</b></div>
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
                labels={"dpiit_count": "Registered DPIIT Startups (Log)", "funded_rate_pct": "Funded Rate (%)"},
                height=390,
            )
            if res["dpiit_n"] > 0:
                fig.add_trace(
                    go.Scatter(
                        x=[res["dpiit_n"]],
                        y=[res["rate"]],
                        mode="markers+text",
                        marker=dict(size=18, color="#EF4444", symbol="star", line=dict(width=2, color="white")),
                        text=["YOU ARE HERE"],
                        textposition="top center",
                        name="Selected Segment",
                    )
                )
            fig.update_layout(margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, **ST_FULL_WIDTH)

        with col_right:
            st.subheader("Model Validation Scorecard")
            st.dataframe(scorecard, hide_index=True, **ST_FULL_WIDTH)

        p_col, i_col = st.columns(2)
        with p_col:
            peers_df, scope = get_same_stage_peers(knn_pool, industry, city, stage, float(target_ask_usd))
            st.subheader(f"Top Same-Stage Peers ({scope})")
            st.dataframe(peers_df, hide_index=True, **ST_FULL_WIDTH)

        with i_col:
            inv_df = get_recommended_investors(knn_pool, industry, city, stage, float(target_ask_usd))
            st.subheader(f"Recommended Investors for ${target_ask_usd:,.0f} Ask")
            if not inv_df.empty:
                st.dataframe(inv_df.drop(columns=["Relevance %"], errors="ignore"), hide_index=True, **ST_FULL_WIDTH)

    with tab2:
        st.subheader(f"India Venture Ecosystem Overview (All {len(df_all):,} Deals)")
        c_a, c_b = st.columns(2)
        with c_a:
            city_counts = df_all["city_clean"].value_counts().reset_index()
            city_counts.columns = ["City", "Funded Deals"]
            st.plotly_chart(px.bar(city_counts, x="City", y="Funded Deals", title="Funded Deals by Indian City Hub"), **ST_FULL_WIDTH)
        with c_b:
            ind_counts = df_all["industry_cluster"].value_counts().reset_index()
            ind_counts.columns = ["Industry", "Funded Deals"]
            st.plotly_chart(px.bar(ind_counts, x="Funded Deals", y="Industry", orientation="h", title="Funded Deals by Sector"), **ST_FULL_WIDTH)


def main():
    bundle, df_all, sat_niche, scorecard, knn_pool, val_details, engine_mode = init_workspace()
    with st.sidebar:
        st.markdown("### VenturePulse")
        st.caption("TalentSprint DA Capstone · Team 17")
        view_mode = st.radio(
            "Dashboard View",
            ["Upgraded Dashboard (3 Tabs)", "Original Classic View (2 Tabs)"],
            index=0,
            key="vp_view_mode",
        )
        st.divider()
        st.success(f"Engine: {engine_mode}")
        st.markdown(
            f"- **Tracked VC Deals:** `{len(df_all):,}`\n"
            f"- **Unique Startups:** `{df_all['startup_key'].nunique():,}`\n"
            f"- **Clean VC Rounds:** `{val_details['clean_vc_rows']:,}`"
        )

    if view_mode == "Original Classic View (2 Tabs)":
        render_classic_view(bundle, df_all, sat_niche, scorecard, knn_pool)
    else:
        render_upgraded_dashboard(bundle, df_all, sat_niche, scorecard, knn_pool, val_details)


if __name__ == "__main__":
    main()
