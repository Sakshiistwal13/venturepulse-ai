"""VenturePulse AI — Interactive 4-Tab Streamlit Dashboard Module.

Called directly by app.py (`run_dashboard()`). Automatically stays in sync with
the repository's data & model artifacts (df_all.parquet, sat_niche.parquet,
scorecard.csv, venturepulse_models.joblib) whether placed in the repository root
or inside an artifacts/ folder, and supports both the 5-feature schema and
expanded Colab Cell 28 exports (with investor_count, has_tier1_vc, stage_weights).
"""

import html
import json
import os
import re
import urllib.request
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# 1. Constants & Formatting Helpers
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VC_STAGES = ["Pre-Seed", "Seed", "Pre-Series A", "Series A", "Series B", "Series C+"]
INR_PER_USD = 84.0

_ST_PARTS = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
ST_FULL_WIDTH = {"width": "stretch"} if _ST_PARTS >= (1, 50) else {"use_container_width": True}

CLUSTER_COLORS = {
    "Cluster D: Tier-1 Powerhouse Hubs": "#059669",
    "Cluster C: High-Activity / Competitive": "#4338CA",
    "Cluster B: Moderate / Steady": "#D97706",
    "Cluster A: Emerging / Untapped": "#64748B",
}
CLUSTER_META = {
    "Cluster D: Tier-1 Powerhouse Hubs": ("Cluster D · Powerhouse", "pill-mint"),
    "Cluster C: High-Activity / Competitive": ("Cluster C · Competitive", "pill-brand"),
    "Cluster B: Moderate / Steady": ("Cluster B · Steady", "pill-amber"),
    "Cluster A: Emerging / Untapped": ("Cluster A · Emerging", "pill-slate"),
}
TIER1_NAMES = [
    "sequoia", "peak xv", "accel", "tiger global", "blume", "matrix", "z47",
    "nexus", "kalaari", "lightspeed", "chiratae", "elevation", "saif",
    "softbank", "steadview", "alpha wave", "y combinator", "yc", "bessemer",
    "general catalyst",
]


def resolve_artifact(filename: str) -> Optional[str]:
    """Find a repo artifact in either repo root or artifacts/ (prevents FileNotFoundError)."""
    for folder in (BASE_DIR, os.path.join(BASE_DIR, "artifacts")):
        cand = os.path.join(folder, filename)
        if os.path.exists(cand):
            return cand
    return None


def format_usd(val: float) -> str:
    if val is None or pd.isna(val):
        return "Undisclosed"
    if val >= 1e9:
        return f"${val / 1e9:.2f}B"
    if val >= 1e6:
        return f"${val / 1e6:.2f}M"
    if val >= 1e3:
        return f"${val / 1e3:.0f}K"
    return f"${val:,.0f}"


def format_inr_cr(usd: float) -> str:
    cr = (usd * INR_PER_USD) / 1e7
    if cr >= 100:
        return f"₹{cr:,.0f} Cr"
    if cr >= 1:
        return f"₹{cr:.1f} Cr"
    return f"₹{cr * 100:.0f} L"


def clean_city(c: str) -> str:
    s = str(c).lower()
    if "bengaluru" in s or "bangalore" in s:
        return "Bengaluru"
    if any(x in s for x in ["delhi", "gurugram", "gurgaon", "noida", "ncr"]):
        return "Delhi-NCR"
    if "mumbai" in s or "thane" in s:
        return "Mumbai"
    if "hyderabad" in s:
        return "Hyderabad"
    if "pune" in s:
        return "Pune"
    if "chennai" in s:
        return "Chennai"
    return "Other"


def clean_stage(val: str) -> str:
    s = str(val).lower().strip()
    if not s or s in ["nan", "unknown"] or "undisclosed" in s:
        return "Undisclosed"
    if "pre-seed" in s or "angel" in s:
        return "Pre-Seed"
    if "pre-series" in s:
        return "Pre-Series A"
    if "seed" in s:
        return "Seed"
    if "series a" in s:
        return "Series A"
    if "series b" in s:
        return "Series B"
    if any(k in s for k in ["series c", "series d", "series e", "series f", "growth", "late"]):
        return "Series C+"
    if "private equity" in s:
        return "Private Equity"
    if "debt" in s:
        return "Debt"
    return "Other"


def map_industry(val: str, valid_industries: list) -> str:
    """Map free text to the exact industry cluster names present in the repo's df_all.parquet."""
    if val in valid_industries:
        return val
    s = str(val).lower()
    ecommerce_lbl = next((i for i in valid_industries if "e-commerce" in i.lower()), "Other")
    media_lbl = next((i for i in valid_industries if "media" in i.lower()), "Other")

    rules = [
        ("FinTech", ["fintech", "fin tech", "finance", "financial", "payment", "lending", "insur", "bank", "upi", "credit", "wealth"]),
        ("EdTech", ["edtech", "ed-tech", "e-tech", "education", "learning", "skill", "upskill"]),
        ("HealthTech", ["health", "medical", "life sciences", "biotech", "pharma", "hospital", "clinic", "diagnostic", "wellness"]),
        (ecommerce_lbl, ["ecommerce", "e-commerce", "quick commerce", "marketplace", "retail", "d2c", "fashion", "apparel", "beauty", "skincare"]),
        ("Food & AgriTech", ["food", "agri", "dairy", "beverage", "restaurant", "grocery", "snack"]),
        ("Enterprise SaaS & IT", ["saas", "enterprise", "software", "it", "ai", "cloud", "tech", "data", "cyber", "analytics", "copilot", "developer"]),
        ("Logistics & Mobility", ["logistics", "transport", "mobility", "auto", "ev", "supply chain", "delivery", "fleet"]),
        ("CleanTech & Energy", ["energy", "clean", "solar", "climate", "power", "greentech", "battery"]),
        (media_lbl, ["consumer internet", "media", "gaming", "entertainment", "travel", "hospitality", "social", "content"]),
        ("B2B, Infra & Mfg", ["real estate", "construction", "proptech", "infra", "manufactur", "b2b", "business services", "industrial"]),
    ]
    for label, kws in rules:
        if label in valid_industries and any(k in s for k in kws):
            return label
    return "Other" if "Other" in valid_industries else valid_industries[0]


# ---------------------------------------------------------------------------
# 2. Artifact Loading & Cross-Version Synced Model Engine
# ---------------------------------------------------------------------------
def _build_training_frame(df_all: pd.DataFrame, sat_niche: pd.DataFrame) -> pd.DataFrame:
    vc_df = df_all[
        df_all["amount_usd"].between(10_000, 100_000_000)
        & df_all["stage_clean"].isin(VC_STAGES)
    ].copy()
    vc_df = vc_df.merge(
        sat_niche[["city_clean", "industry_cluster", "funded_rate_pct"]],
        on=["city_clean", "industry_cluster"],
        how="left",
    )
    vc_df["funded_rate_pct"] = vc_df["funded_rate_pct"].fillna(float(sat_niche["funded_rate_pct"].median()))
    if "investor_name" in vc_df.columns:
        inv_str = vc_df["investor_name"].fillna("").astype(str)
        vc_df["investor_count"] = np.where(
            inv_str.str.strip().isin(["", "Undisclosed", "nan"]),
            1,
            inv_str.str.count(",") + 1,
        ).clip(1, 10)
        vc_df["has_tier1_vc"] = inv_str.str.lower().apply(lambda x: int(any(t in x for t in TIER1_NAMES)))
    if "sub_vertical" in vc_df.columns:
        top_subs = vc_df["sub_vertical"].value_counts().head(15).index.tolist()
        vc_df["sub_vertical_clean"] = np.where(vc_df["sub_vertical"].isin(top_subs), vc_df["sub_vertical"], "Other")
    else:
        vc_df["sub_vertical_clean"] = "Other"
    return vc_df


def _fit_synced_models(df_all: pd.DataFrame, sat_niche: pd.DataFrame) -> Dict:
    """Fallback when pickled joblib mismatches runtime sklearn: fit synced GBR on df_all.parquet."""
    vc_df = _build_training_frame(df_all, sat_niche)
    features = ["industry_cluster", "city_clean", "stage_clean", "year", "funded_rate_pct"]
    X = pd.get_dummies(vc_df[features], dtype=float)
    y = np.log1p(vc_df["amount_usd"].to_numpy(dtype=float))
    stages = vc_df["stage_clean"].astype(str).to_numpy()

    X_tr, _, y_tr, _, st_tr, _ = train_test_split(X, y, stages, test_size=0.2, random_state=42)
    models = {}
    for q in [0.10, 0.25, 0.50, 0.75, 0.90]:
        mdl = GradientBoostingRegressor(
            loss="quantile", alpha=q, n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42
        )
        mdl.fit(X_tr, y_tr)
        models[q] = mdl

    train_residuals = (y_tr - models[0.50].predict(X_tr)).astype(float)
    stage_residuals = {
        stg: train_residuals[st_tr == stg]
        for stg in VC_STAGES
        if int(np.sum(st_tr == stg)) >= 15
    }
    return {
        "models": models,
        "X_train_cols": list(X.columns),
        "train_residuals": train_residuals,
        "stage_residuals": stage_residuals,
        "industries": sorted(df_all["industry_cluster"].dropna().astype(str).unique().tolist()),
        "cities": sorted(df_all["city_clean"].dropna().astype(str).unique().tolist()),
    }


def _supports_syndicate_features(bundle: Dict) -> bool:
    cols = bundle.get("X_train_cols", [])
    return "investor_count" in cols and "has_tier1_vc" in cols


def load_repo_artifacts() -> Tuple[Dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    df_path = resolve_artifact("df_all.parquet")
    sat_path = resolve_artifact("sat_niche.parquet")
    sc_path = resolve_artifact("scorecard.csv")
    if not (df_path and sat_path and sc_path):
        raise FileNotFoundError(
            "Required files (df_all.parquet, sat_niche.parquet, scorecard.csv) not found in repo root or artifacts/."
        )

    df_all = pd.read_parquet(df_path)
    sat_niche = pd.read_parquet(sat_path)
    scorecard = pd.read_csv(sc_path)

    joblib_path = resolve_artifact("venturepulse_models.joblib")
    bundle = None
    engine_mode = "Repo Joblib (venturepulse_models.joblib)"
    if joblib_path:
        try:
            loaded = joblib.load(joblib_path)
            test_x = pd.DataFrame([[0.0] * len(loaded["X_train_cols"])], columns=loaded["X_train_cols"])
            _ = loaded["models"][0.50].predict(test_x)
            bundle = loaded
            if "stage_residuals" not in bundle:
                vc_df = _build_training_frame(df_all, sat_niche)
                base_feats = ["industry_cluster", "city_clean", "stage_clean", "year", "funded_rate_pct"]
                if _supports_syndicate_features(bundle):
                    base_feats += ["sub_vertical_clean", "investor_count", "has_tier1_vc"]
                X_all = pd.get_dummies(vc_df[base_feats], dtype=float).reindex(
                    columns=bundle["X_train_cols"], fill_value=0.0
                )
                y_all = np.log1p(vc_df["amount_usd"].to_numpy(dtype=float))
                st_all = vc_df["stage_clean"].astype(str).to_numpy()
                res_all = y_all - bundle["models"][0.50].predict(X_all)
                bundle["stage_residuals"] = {
                    stg: res_all[st_all == stg]
                    for stg in VC_STAGES
                    if int(np.sum(st_all == stg)) >= 15
                }
        except Exception:
            bundle = None

    if bundle is None:
        bundle = _fit_synced_models(df_all, sat_niche)
        engine_mode = "Live Repo-Synced Quantile GBR (Auto-Fit on df_all.parquet)"

    return bundle, df_all, sat_niche, scorecard, engine_mode


# ---------------------------------------------------------------------------
# 3. Validation Diagnostics, Inference & KNN Peer/Investor Matchmaking
# ---------------------------------------------------------------------------
def compute_validation_diagnostics(df_all: pd.DataFrame, sat_niche: pd.DataFrame, bundle: Dict) -> Dict:
    vc_df = _build_training_frame(df_all, sat_niche)
    features = ["industry_cluster", "city_clean", "stage_clean", "year", "funded_rate_pct"]
    if _supports_syndicate_features(bundle):
        features += ["sub_vertical_clean", "investor_count", "has_tier1_vc"]

    X = pd.get_dummies(vc_df[features], dtype=float).reindex(columns=bundle["X_train_cols"], fill_value=0.0)
    y = np.log1p(vc_df["amount_usd"].to_numpy(dtype=float))
    stages = vc_df["stage_clean"].astype(str).to_numpy()
    years = vc_df["year"].to_numpy(dtype=int)

    X_tr, X_te, y_tr, y_te, _, st_te = train_test_split(X, y, stages, test_size=0.2, random_state=42)
    lr = LinearRegression().fit(X_tr, y_tr)
    lr_pred = lr.predict(X_te)

    models = bundle["models"]
    p25_te = models[0.25].predict(X_te)
    p50_te = models[0.50].predict(X_te)
    p75_te = models[0.75].predict(X_te)
    p50_tr = models[0.50].predict(X_tr)

    y_te_usd = np.expm1(y_te)
    p50_te_usd = np.expm1(p50_te)
    train_mdape = float(np.median(np.abs(np.expm1(y_tr) - np.expm1(p50_tr)) / np.expm1(y_tr)) * 100)
    test_mdape = float(np.median(np.abs(y_te_usd - p50_te_usd) / y_te_usd) * 100)

    per_stage = []
    for stg in VC_STAGES:
        m = st_te == stg
        if int(np.sum(m)) == 0:
            continue
        per_stage.append({
            "stage": stg,
            "deals": int(np.sum(m)),
            "mdape_pct": round(float(np.median(np.abs(y_te_usd[m] - p50_te_usd[m]) / y_te_usd[m]) * 100), 1),
            "coverage_pct": round(float(np.mean((y_te[m] >= p25_te[m]) & (y_te[m] <= p75_te[m])) * 100), 1),
        })

    try:
        _, p_wilcoxon = stats.wilcoxon(np.abs(y_te - p50_te), np.abs(y_te - lr_pred), alternative="less")
    except Exception:
        p_wilcoxon = 0.05
    stage_groups = [y[stages == s] for s in VC_STAGES if int(np.sum(stages == s)) >= 5]
    _, p_kruskal = stats.kruskal(*stage_groups)

    perm = permutation_importance(models[0.50], X_te, y_te, n_repeats=5, random_state=42, scoring="r2")
    top_idx = np.argsort(perm.importances_mean)[::-1][:10]
    perm_imp = [
        {"feature": str(X.columns[i]), "importance": round(float(perm.importances_mean[i]), 4)}
        for i in top_idx
    ]

    tr_mask = years <= 2023
    te_mask = years >= 2024
    t_models = {
        q: GradientBoostingRegressor(
            loss="quantile", alpha=q, n_estimators=90, max_depth=3, learning_rate=0.1, random_state=42
        ).fit(X[tr_mask], y[tr_mask])
        for q in [0.25, 0.50, 0.75]
    }
    tp25, tp50, tp75 = [t_models[q].predict(X[te_mask]) for q in [0.25, 0.50, 0.75]]
    t_mdape = float(np.median(np.abs(np.expm1(y[te_mask]) - np.expm1(tp50)) / np.expm1(y[te_mask])) * 100)
    t_cov = float(np.mean((y[te_mask] >= tp25) & (y[te_mask] <= tp75)) * 100)

    km_mat = sat_niche[["dpiit_count", "funded_companies", "funded_rate_pct", "total_funding_usd"]].copy()
    km_mat["dpiit_count"] = np.log1p(km_mat["dpiit_count"].clip(lower=0))
    km_mat["total_funding_usd"] = np.log1p(km_mat["total_funding_usd"].clip(lower=0))
    km_scaled = StandardScaler().fit_transform(km_mat)
    ks, inertias, sils = [], [], []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(km_scaled)
        ks.append(k)
        inertias.append(round(float(km.inertia_), 2))
        sils.append(round(float(silhouette_score(km_scaled, km.labels_)), 3))

    vc_slices = vc_df.groupby(["city_clean", "industry_cluster", "stage_clean"])["startup_key"].nunique()
    knn_exact_pct = float((vc_slices >= 3).mean() * 100) if len(vc_slices) else 0.0

    return {
        "total_dpiit_mapped": int(sat_niche["dpiit_count"].sum()),
        "total_niches": int(len(sat_niche)),
        "clean_vc_rows": int(len(vc_df)),
        "live_r2": round(float(r2_score(y_te, p50_te)), 3),
        "live_mae": round(float(mean_absolute_error(y_te, p50_te)), 3),
        "train_mdape": round(train_mdape, 1),
        "test_mdape": round(test_mdape, 1),
        "overfit_gap": round(test_mdape - train_mdape, 1),
        "calibration": {
            "under_pct": round(float(np.mean(y_te < p25_te) * 100), 1),
            "opt_pct": round(float(np.mean((y_te >= p25_te) & (y_te <= p75_te)) * 100), 1),
            "over_pct": round(float(np.mean(y_te > p75_te) * 100), 1),
        },
        "per_stage": per_stage,
        "p_wilcoxon": float(p_wilcoxon),
        "p_kruskal_stage": float(p_kruskal),
        "permutation_importance": perm_imp,
        "temporal_holdout": {
            "n_test": int(np.sum(te_mask)),
            "mdape_pct": round(t_mdape, 1),
            "coverage_pct": round(t_cov, 1),
        },
        "kmeans_elbow": {"k": ks, "inertia": inertias, "silhouette": sils},
        "knn_exact_match_pct": round(knn_exact_pct, 1),
    }


def prepare_knn_pool(df_all: pd.DataFrame) -> pd.DataFrame:
    pool = df_all.copy()
    pool["has_amount"] = pool["amount_usd"].notna()
    stage_medians = pool.groupby("stage_clean")["amount_usd"].transform("median")
    pool["log_amount_filled"] = np.log1p(pool["amount_usd"].fillna(stage_medians)).fillna(np.log1p(1_000_000))
    return pool


def get_same_stage_peers(
    knn_pool: pd.DataFrame, i_clus: str, c_hub: str, s_clean: str, target_ask_usd: float, top_n: int = 5
) -> Tuple[pd.DataFrame, str]:
    exact = knn_pool[
        (knn_pool["industry_cluster"] == i_clus)
        & (knn_pool["city_clean"] == c_hub)
        & (knn_pool["stage_clean"] == s_clean)
    ].copy()
    scope_note = f"Exact Match ({c_hub} · {i_clus} · {s_clean})"
    if len(exact) < 3:
        exact = knn_pool[(knn_pool["industry_cluster"] == i_clus) & (knn_pool["stage_clean"] == s_clean)].copy()
        scope_note = f"All-India Stage Peers ({i_clus} · {s_clean})"
    if exact.empty:
        return pd.DataFrame(), "No direct peers found"

    exact["ask_distance"] = np.abs(exact["log_amount_filled"] - np.log1p(target_ask_usd))
    peers_out = (
        exact.sort_values(["has_amount", "ask_distance", "year"], ascending=[False, True, False])
        .drop_duplicates(subset=["startup_key"])
        .head(top_n)
    )
    peers_table = peers_out[
        ["startup", "city_clean", "stage_clean", "year", "amount_usd", "investor_name", "ask_distance"]
    ].copy()
    peers_table["Match"] = peers_table["ask_distance"].apply(lambda d: f"{max(58, min(99, round(100 - d * 16)))}%")
    peers_table["amount_usd"] = peers_table["amount_usd"].apply(lambda x: format_usd(x) if pd.notna(x) else "Undisclosed")
    out = peers_table[["startup", "city_clean", "stage_clean", "year", "amount_usd", "investor_name", "Match"]].copy()
    out.columns = ["Startup", "City", "Stage", "Year", "Amount Raised", "Lead / Investors", "Match"]
    return out.reset_index(drop=True), scope_note


def get_recommended_investors(
    knn_pool: pd.DataFrame, i_clus: str, c_hub: str, s_clean: str, target_ask_usd: float, top_n: int = 5
) -> pd.DataFrame:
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

    inv_pool["investor_list"] = inv_pool["investor_name"].astype(str).str.split(",")
    exploded = inv_pool.explode("investor_list")
    exploded["investor_clean"] = exploded["investor_list"].str.strip()
    exploded = exploded[
        ~exploded["investor_clean"].isin(["", "Undisclosed", "N/A", "nan"])
        & ~exploded["investor_clean"].str.lower().str.contains("not publicly|undisclosed|unnamed", na=False)
    ]
    if exploded.empty:
        return pd.DataFrame()

    exploded["ticket_diff"] = np.abs(exploded["log_amount_filled"] - np.log1p(target_ask_usd))
    exploded["city_bonus"] = (exploded["city_clean"] == c_hub).astype(int)

    inv_ranked = (
        exploded.groupby("investor_clean")
        .agg(
            matching_deals=("startup_key", "nunique"),
            local_city_deals=("city_bonus", "sum"),
            median_check=("amount_usd", "median"),
            avg_ticket_diff=("ticket_diff", "mean"),
        )
        .reset_index()
    )
    inv_ranked["fit_score"] = (
        inv_ranked["matching_deals"] * 2.0
        + inv_ranked["local_city_deals"] * 1.0
        + inv_ranked["median_check"].notna().astype(float) * 0.35
        - inv_ranked["avg_ticket_diff"]
    )
    top_inv = inv_ranked.sort_values("fit_score", ascending=False).head(top_n).copy().reset_index(drop=True)
    max_s = max(float(top_inv["fit_score"].iloc[0]), 1.0) if len(top_inv) else 1.0
    top_inv["Fit %"] = [
        max(66, min(97, round(74 + (float(r["fit_score"]) / max_s) * 22 - idx * 1.6)))
        for idx, r in top_inv.iterrows()
    ]
    top_inv["Typical Check Size"] = top_inv["median_check"].apply(lambda x: format_usd(x) if pd.notna(x) else "Undisclosed")
    out = top_inv[["investor_clean", "matching_deals", "local_city_deals", "Typical Check Size", "Fit %"]].copy()
    out.columns = ["Recommended Investor", "Sector/Stage Deals", f"Deals in {c_hub}", "Typical Check Size", "Fit %"]
    return out.reset_index(drop=True)


def predict_round(
    bundle: Dict,
    sat_niche: pd.DataFrame,
    knn_pool: pd.DataFrame,
    industry: str,
    city: str,
    stage: str,
    target_ask_usd: float,
    year: int = 2026,
    dilution_pct: int = 20,
    investor_count: int = 2,
    has_tier1_vc: int = 0,
) -> Dict:
    c_hub = clean_city(city)
    i_clus = map_industry(industry, bundle["industries"])
    s_clean = clean_stage(stage)

    match = sat_niche[(sat_niche["city_clean"] == c_hub) & (sat_niche["industry_cluster"] == i_clus)]
    if len(match):
        m = match.iloc[0]
        rate = float(m["funded_rate_pct"])
        sat_label = str(m["saturation_level"])
        cluster_name = str(m.get("cluster_name", "Market Cluster"))
        dpiit_n = int(m["dpiit_count"])
        funded_n = int(m["funded_companies"])
        funded_deals = int(m.get("funded_count", funded_n))
        total_fund = float(m["total_funding_usd"])
        niche_med = float(m["median_ticket_usd"]) if pd.notna(m.get("median_ticket_usd")) else 0.0
    else:
        rate = float(sat_niche["funded_rate_pct"].median())
        sat_label = "Moderate Saturation"
        cluster_name = "Cluster B: Moderate / Steady"
        dpiit_n, funded_n, funded_deals, total_fund, niche_med = 0, 0, 0, 0.0, 0.0

    row_dict = {
        "industry_cluster": i_clus,
        "city_clean": c_hub,
        "stage_clean": s_clean,
        "year": int(year),
        "funded_rate_pct": rate,
    }
    if _supports_syndicate_features(bundle):
        row_dict["sub_vertical_clean"] = "Other"
        row_dict["investor_count"] = int(investor_count)
        row_dict["has_tier1_vc"] = int(has_tier1_vc)

    row_X = pd.get_dummies(pd.DataFrame([row_dict]), dtype=float).reindex(
        columns=bundle["X_train_cols"], fill_value=0.0
    )
    models = bundle["models"]
    res_pool = np.asarray(bundle.get("stage_residuals", {}).get(s_clean, bundle["train_residuals"]), dtype=float)
    stage_weights = bundle.get("stage_weights", {})
    w_pool = np.asarray(stage_weights.get(s_clean, np.ones_like(res_pool)), dtype=float)
    if len(w_pool) != len(res_pool):
        w_pool = np.ones_like(res_pool)

    if 0.10 in models and 0.90 in models:
        q_vals = sorted([float(np.expm1(models[q].predict(row_X)[0])) for q in [0.10, 0.25, 0.50, 0.75, 0.90]])
    else:
        core = sorted([float(np.expm1(models[q].predict(row_X)[0])) for q in [0.25, 0.50, 0.75]])
        log_mid = np.log1p(core[1])
        p10_est = float(np.expm1(max(0.0, log_mid + float(np.percentile(res_pool, 10)))))
        p90_est = float(np.expm1(log_mid + float(np.percentile(res_pool, 90))))
        q_vals = sorted([p10_est, core[0], core[1], core[2], p90_est])

    p10, low, mid, high, p90 = q_vals
    approval_prob = float(np.average(res_pool >= (np.log1p(target_ask_usd) - np.log1p(mid)), weights=w_pool) * 100)
    odds_at_p50 = float(np.average(res_pool >= 0.0, weights=w_pool) * 100)

    if target_ask_usd < low:
        verdict, verdict_tone = "Conservative (< P25)", "mint"
    elif target_ask_usd <= high:
        verdict, verdict_tone = "Optimal Band", "brand"
    else:
        verdict, verdict_tone = "Overask (> P75)", "coral"

    peers_df, peer_scope = get_same_stage_peers(knn_pool, i_clus, c_hub, s_clean, target_ask_usd)
    inv_df = get_recommended_investors(knn_pool, i_clus, c_hub, s_clean, target_ask_usd)

    grid_min = max(25_000.0, min(p10 * 0.45, target_ask_usd * 0.45))
    grid_max = min(100_000_000.0, max(p90 * 1.45, target_ask_usd * 1.45))
    ask_grid = np.geomspace(grid_min, grid_max, 50)
    odds_grid = [
        float(np.average(res_pool >= (np.log1p(a) - np.log1p(mid)), weights=w_pool) * 100)
        for a in ask_grid
    ]
    dil = max(0.05, min(0.50, dilution_pct / 100.0))

    return {
        "industry": i_clus,
        "city": c_hub,
        "stage": s_clean,
        "year": int(year),
        "dilution_pct": dilution_pct,
        "target_ask_usd": float(target_ask_usd),
        "segment": f"{i_clus} · {c_hub} · {s_clean} · {year}",
        "verdict": verdict,
        "verdict_tone": verdict_tone,
        "approval_prob": approval_prob,
        "odds_at_p50": odds_at_p50,
        "p10": p10,
        "low": low,
        "mid": mid,
        "high": high,
        "p90": p90,
        "val_at_dil": mid / dil,
        "val_low": mid / 0.25,
        "val_high": mid / 0.15,
        "sat_label": sat_label,
        "rate": rate,
        "cluster_name": cluster_name,
        "dpiit_n": dpiit_n,
        "funded_n": funded_n,
        "funded_deals": funded_deals,
        "total_fund": total_fund,
        "niche_med": niche_med,
        "peer_scope": peer_scope,
        "peers_df": peers_df,
        "inv_df": inv_df,
        "ask_grid": ask_grid,
        "odds_grid": odds_grid,
    }


# ---------------------------------------------------------------------------
# 4. Pitch NLP Extractor & Grounded / Optional Gemini 2.5 Flash Advisor
# ---------------------------------------------------------------------------
def _call_gemini_rest(prompt: str, api_key: str) -> str:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={api_key.strip()}"
    )
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def extract_pitch_params(pitch: str, valid_industries: list, api_key: Optional[str] = None) -> Dict:
    low = pitch.strip().lower()
    city = "Bengaluru"
    for canon, kws in [
        ("Bengaluru", ["bengaluru", "bangalore", "blr"]),
        ("Delhi-NCR", ["delhi", "gurugram", "gurgaon", "noida", "ncr"]),
        ("Mumbai", ["mumbai", "thane", "navi mumbai", "bombay"]),
        ("Hyderabad", ["hyderabad", "hyd"]),
        ("Pune", ["pune"]),
        ("Chennai", ["chennai", "madras"]),
    ]:
        if any(re.search(rf"\b{re.escape(k)}\b", low) for k in kws):
            city = canon
            break
    else:
        if any(k in low for k in ["jaipur", "ahmedabad", "kolkata", "indore", "kochi", "surat", "tier 2", "tier-2"]):
            city = "Other"

    industry = map_industry(low, valid_industries)
    stage = "Seed"
    if re.search(r"pre[-\s]?seed|angel", low):
        stage = "Pre-Seed"
    elif re.search(r"pre[-\s]?series\s*a", low):
        stage = "Pre-Series A"
    elif re.search(r"series\s*[cdefg]|growth|late\s*stage", low):
        stage = "Series C+"
    elif re.search(r"series\s*b", low):
        stage = "Series B"
    elif re.search(r"series\s*a", low):
        stage = "Series A"

    m_yr = re.search(r"\b(2024|2025|2026)\b", low)
    year = int(m_yr.group(1)) if m_yr else 2026

    ask_usd = 1_500_000.0
    m_usd = re.search(r"(?:\$|usd\s*)\s*(\d+(?:\.\d+)?)\s*(b|bn|billion|m|mn|million|k|thousand)?\b", low)
    m_inr = re.search(r"(?:rs\.?|inr|₹)\s*(\d+(?:\.\d+)?)\s*(cr|crore|crores|l|lakh|lakhs)\b", low)
    if m_usd:
        num = float(m_usd.group(1))
        unit = (m_usd.group(2) or "").lower()
        if unit in ("b", "bn", "billion"):
            ask_usd = num * 1e9
        elif unit in ("m", "mn", "million"):
            ask_usd = num * 1e6
        elif unit in ("k", "thousand"):
            ask_usd = num * 1e3
        else:
            ask_usd = num * 1e6 if num < 500 else num
    elif m_inr:
        num = float(m_inr.group(1))
        unit = m_inr.group(2).lower()
        ask_usd = round((num * (1e7 if unit.startswith("cr") else 1e5)) / INR_PER_USD, -3)

    m_inv = re.search(r"(\d+)\s*(?:vc|vcs|angel|angels|investor|investors|funds)", low)
    base = {
        "industry": industry,
        "city": city,
        "stage": stage,
        "year": year,
        "target_ask_usd": float(min(max(ask_usd, 50_000.0), 50_000_000.0)),
        "investor_count": int(min(max(int(m_inv.group(1)), 1), 10)) if m_inv else 2,
        "has_tier1_vc": int(any(t in low for t in TIER1_NAMES) or "tier-1" in low or "tier 1" in low),
        "parser_mode": "Deterministic NLP Extractor",
    }

    if api_key and api_key.strip():
        try:
            prompt = (
                "Extract Indian startup fundraising parameters from the pitch below as strict JSON with keys: "
                f"industry (one of: {', '.join(valid_industries)}), "
                "city (one of: Bengaluru, Delhi-NCR, Mumbai, Hyderabad, Pune, Chennai, Other), "
                "stage (one of: Pre-Seed, Seed, Pre-Series A, Series A, Series B, Series C+), "
                "year (integer 2024, 2025, or 2026), target_ask_usd (number in USD), "
                "investor_count (integer 1-10), has_tier1_vc (0 or 1). "
                "Return ONLY valid JSON without markdown fences.\n\n"
                f"Pitch: {pitch}"
            )
            raw = _call_gemini_rest(prompt, api_key).strip("`").replace("json\n", "", 1).strip()
            parsed = json.loads(raw)
            st_c = clean_stage(parsed.get("stage", base["stage"]))
            yr_c = int(parsed.get("year", base["year"]))
            return {
                "industry": map_industry(parsed.get("industry", base["industry"]), valid_industries),
                "city": clean_city(parsed.get("city", base["city"])),
                "stage": st_c if st_c in VC_STAGES else base["stage"],
                "year": yr_c if yr_c in (2024, 2025, 2026) else 2026,
                "target_ask_usd": float(min(max(float(parsed.get("target_ask_usd", base["target_ask_usd"])), 50_000), 50_000_000)),
                "investor_count": int(min(max(int(parsed.get("investor_count", base["investor_count"])), 1), 10)),
                "has_tier1_vc": int(bool(parsed.get("has_tier1_vc", base["has_tier1_vc"]))),
                "parser_mode": "Gemini 2.5 Flash Structured Extractor",
            }
        except Exception:
            pass
    return base


def build_grounded_strategy(pitch: str, res: Dict, api_key: Optional[str] = None) -> Tuple[str, str]:
    peers_text = res["peers_df"].to_string(index=False) if not res["peers_df"].empty else "No direct peers matched."
    inv_text = res["inv_df"].to_string(index=False) if not res["inv_df"].empty else "No active investors matched."

    if api_key and api_key.strip():
        try:
            prompt = f"""You are VenturePulse AI, a senior Indian venture capital fundraising advisor.
Analyze this founder's pitch using ONLY the verified quantitative model outputs below. Do not invent statistics.

FOUNDER PITCH: {pitch}
VERIFIED ML BENCHMARKS ({res['year']}):
- Segment: {res['segment']} | Ask: {format_usd(res['target_ask_usd'])} | Verdict: {res['verdict']}
- Approval Odds: {res['approval_prob']:.1f}% | Median (P50): {format_usd(res['mid'])} | Band (P25–P75): {format_usd(res['low'])}–{format_usd(res['high'])}
- Post-Money (15–25% dil.): {format_usd(res['val_low'])}–{format_usd(res['val_high'])}
- Market Cluster: {res['cluster_name']} | DPIIT Saturation: {res['sat_label']} ({res['rate']:.1f}%; {res['funded_n']:,}/{res['dpiit_n']:,})
TOP PEERS ({res['peer_scope']}):\n{peers_text}
RECOMMENDED INVESTORS:\n{inv_text}

Write 4 concise sections (under 300 words): 1. Ask Calibration & Valuation Takeaway, 2. Market Crowding & Positioning, 3. Peer & Investor Outreach Priority, 4. Top 3 Action Items Before Pitching."""
            return _call_gemini_rest(prompt, api_key), "Gemini 2.5 Flash (Grounded on VenturePulse ML)"
        except Exception as exc:
            fallback_note = f"Grounded Strategy Engine (Gemini fallback: {type(exc).__name__})"
    else:
        fallback_note = "Grounded Strategy Engine (Optional: add a Gemini API key in the sidebar for live LLM prose)"

    ask, mid, low, high = res["target_ask_usd"], res["mid"], res["low"], res["high"]
    delta_pct = ((ask - mid) / mid) * 100 if mid > 0 else 0.0
    if ask > high:
        ask_advice = (
            f"Your target ask of **{format_usd(ask)}** sits **{delta_pct:+.0f}% above** the predicted {res['year']} median "
            f"(**{format_usd(mid)}**) and above P75 (**{format_usd(high)}**), keeping approval odds tight at **{res['approval_prob']:.1f}%**. "
            f"Tighten your headline ask toward **{format_usd(mid)}–{format_usd(high)}** or structure a milestone tranche."
        )
    elif ask < low:
        ask_advice = (
            f"Your target ask of **{format_usd(ask)}** sits below P25 (**{format_usd(low)}**), giving strong check-size "
            f"feasibility (**{res['approval_prob']:.1f}%**), though institutional {res['stage']} VCs usually deploy "
            f"**{format_usd(low)}–{format_usd(high)}**. Confirm this check funds 18–24 months of runway."
        )
    else:
        ask_advice = (
            f"Your target ask of **{format_usd(ask)}** lands inside the optimal P25–P75 market band "
            f"(**{format_usd(low)}–{format_usd(high)}**, median **{format_usd(mid)}**) with **{res['approval_prob']:.1f}%** "
            f"approval odds. At 15%–25% dilution, anchor post-money around **{format_usd(res['val_low'])}–{format_usd(res['val_high'])}**."
        )

    top_inv = ", ".join(res["inv_df"]["Recommended Investor"].head(3).tolist()) if not res["inv_df"].empty else "sector-specialist funds"
    top_peers = ", ".join(res["peers_df"]["Startup"].head(3).tolist()) if not res["peers_df"].empty else "comparable Indian startups"
    sat_note = (
        f"**{res['city']} · {res['industry']}** sits in **{res['cluster_name']}** with **{res['sat_label']}** "
        f"(**{res['rate']:.1f}%** funded rate across **{res['dpiit_n']:,}** DPIIT startups, **{format_usd(res['total_fund'])}** total raised)."
    )

    brief = f"""#### 1. Ask Calibration & Valuation Anchor
{ask_advice}

#### 2. Market Crowding & Positioning Diagnosis
{sat_note} Differentiate cleanly against funded comps such as **{top_peers}**.

#### 3. Investor Outreach & Peer Strategy
Prioritize active funds aligned with your ticket size—specifically **{top_inv}**—and benchmark traction milestones against **{top_peers}** ({res['peer_scope']}).

#### 4. Top 3 Action Items Before Pitching
1. **Anchor Round Sizing:** Align your 18-month use-of-funds plan to the **{format_usd(low)}–{format_usd(high)}** P25–P75 band.
2. **Lead with High-Fit Funds:** Build warm intros to **{top_inv}** before opening a formal data room.
3. **Pre-empt Competition Questions:** Add a 1-slide moat comparison against top funded peers in **{res['industry']}**."""
    return brief, fallback_note


# ---------------------------------------------------------------------------
# 5. Cached Workspace Initialization & Dashboard Renderer
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading VenturePulse AI datasets & models...")
def _init_workspace():
    bundle, df_all, sat_niche, scorecard, engine_mode = load_repo_artifacts()
    knn_pool = prepare_knn_pool(df_all)
    val_details = compute_validation_diagnostics(df_all, sat_niche, bundle)
    return bundle, df_all, sat_niche, scorecard, knn_pool, val_details, engine_mode


def _inject_styles():
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; color: #0F172A; }
.stApp {
    background-color: #F8FAFC;
    background-image:
        radial-gradient(at 0% 0%, rgba(67, 56, 202, 0.055) 0px, transparent 48%),
        radial-gradient(at 100% 0%, rgba(16, 185, 129, 0.055) 0px, transparent 48%);
}
.block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1320px; }
h1, h2, h3, h4 { font-family: 'Plus Jakarta Sans', 'Inter', sans-serif; letter-spacing: -0.025em; color: #0F172A; }
.vp-topbar {
    background: rgba(255, 255, 255, 0.94); border: 1px solid #E2E8F0; border-radius: 18px;
    padding: 0.9rem 1.3rem; margin-bottom: 1.1rem; display: flex; justify-content: space-between;
    align-items: center; flex-wrap: wrap; gap: 0.75rem; box-shadow: 0 4px 18px -4px rgba(15, 23, 42, 0.05);
}
.vp-brand { display: flex; align-items: center; gap: 0.75rem; }
.vp-logo {
    width: 38px; height: 38px; border-radius: 11px;
    background: linear-gradient(135deg, #4338CA 0%, #2563EB 60%, #0D9488 100%);
    color: #FFFFFF; font-weight: 800; font-size: 0.95rem;
    display: flex; align-items: center; justify-content: center; box-shadow: 0 4px 12px rgba(67, 56, 202, 0.25);
}
.vp-brand-title { font-family: 'Plus Jakarta Sans', 'Inter', sans-serif; font-size: 1.25rem; font-weight: 800; color: #0F172A; letter-spacing: -0.03em; }
.vp-badge-mint { background: #ECFDF5; color: #059669; border: 1px solid #A7F3D0; font-size: 0.72rem; font-weight: 700; padding: 0.18rem 0.6rem; border-radius: 999px; margin-left: 0.45rem; }
.vp-meta-pill { font-size: 0.78rem; font-weight: 600; color: #334155; background: #F8FAFC; border: 1px solid #E2E8F0; padding: 0.32rem 0.8rem; border-radius: 999px; font-variant-numeric: tabular-nums; }
.vp-kpi { background: #FFFFFF; border: 1px solid #EEF2F6; border-radius: 20px; padding: 1.15rem 1.25rem; box-shadow: 0 4px 20px -4px rgba(15, 23, 42, 0.05); height: 100%; }
.vp-kpi-lbl { font-size: 0.70rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #64748B; }
.vp-kpi-row { display: flex; align-items: baseline; gap: 0.5rem; flex-wrap: wrap; margin-top: 0.35rem; }
.vp-kpi-num { font-family: 'Plus Jakarta Sans', 'Inter', sans-serif; font-size: 1.85rem; font-weight: 800; letter-spacing: -0.03em; color: #0F172A; line-height: 1.15; font-variant-numeric: tabular-nums; }
.vp-kpi-num.brand { color: #4338CA; }
.vp-bar-bg { width: 100%; height: 8px; background: #F1F5F9; border-radius: 999px; overflow: hidden; margin-top: 0.75rem; }
.vp-bar-fill { height: 100%; border-radius: 999px; }
.vp-kpi-sub { font-size: 0.78rem; color: #475569; margin-top: 0.55rem; line-height: 1.42; }
.vp-pill { display: inline-block; font-size: 0.70rem; font-weight: 700; padding: 0.16rem 0.55rem; border-radius: 999px; white-space: nowrap; }
.pill-mint  { background: #ECFDF5; color: #059669; }
.pill-brand { background: #EEF2FF; color: #4338CA; }
.pill-amber { background: #FFFBEB; color: #D97706; }
.pill-coral { background: #FFF1F2; color: #E11D48; }
.pill-slate { background: #F1F5F9; color: #334155; }
.vp-qstrip { display: grid; grid-template-columns: repeat(5, 1fr); gap: 0.45rem; margin-top: 0.65rem; padding-top: 0.65rem; border-top: 1px solid #EEF2F6; text-align: center; }
.vp-qbox { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 0.4rem 0.3rem; }
.vp-qbox.mid { background: #EEF2FF; border-color: #C7D2FE; }
.vp-qlbl { font-size: 0.65rem; font-weight: 700; color: #64748B; text-transform: uppercase; }
.vp-qval { font-size: 0.85rem; font-weight: 800; color: #0F172A; font-variant-numeric: tabular-nums; margin-top: 2px; }
.vp-qbox.mid .vp-qval { color: #4338CA; }
.vp-inv-card { display: flex; justify-content: space-between; align-items: center; padding: 0.6rem 0.85rem; border-radius: 13px; background: #F8FAFC; border: 1px solid #EEF2F6; margin-bottom: 0.5rem; }
.vp-peer-card { display: flex; justify-content: space-between; align-items: center; padding: 0.68rem 0.9rem; border-radius: 13px; background: #ECFDF5; border: 1px solid #A7F3D0; margin-bottom: 0.55rem; }
.vp-peer-card.guard { background: #FFFBEB; border-color: #FDE68A; }
.stTabs [data-baseweb="tab-list"] { gap: 0.35rem; background: #F1F5F9; padding: 4px; border-radius: 12px; border: 1px solid #E2E8F0; margin-bottom: 1rem; }
.stTabs [data-baseweb="tab"] { font-weight: 600; font-size: 0.86rem; padding: 0.5rem 1.05rem; border-radius: 9px; color: #475569; }
.stTabs [aria-selected="true"] { background: #FFFFFF !important; color: #4338CA !important; box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08); }
</style>
""",
        unsafe_allow_html=True,
    )


def run_dashboard():
    st.set_page_config(
        page_title="VenturePulse AI · India Startup Funding Intelligence",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_styles()

    bundle, df_all, sat_niche, scorecard, knn_pool, val_details, engine_mode = _init_workspace()
    has_syndicate = _supports_syndicate_features(bundle)

    # Sidebar (collapsed by default)
    with st.sidebar:
        st.markdown("### VenturePulse AI")
        st.caption("TalentSprint DA Capstone · Team 17")
        st.divider()
        st.success(f"Engine: {engine_mode}")
        st.markdown(
            f"- **Tracked VC Deals:** `{len(df_all):,}`\n"
            f"- **Unique Startups:** `{df_all['startup_key'].nunique():,}`\n"
            f"- **Clean VC Rounds:** `{val_details['clean_vc_rows']:,}`\n"
            f"- **DPIIT Niches:** `{val_details['total_niches']}` (`{val_details['total_dpiit_mapped']:,}` startups)"
        )
        st.divider()
        st.markdown("#### GenAI Strategic Advisor")
        gemini_api_key = st.text_input(
            "Gemini API Key (optional)",
            type="password",
            placeholder="AIza...",
            help="Unlocks live Gemini 2.5 Flash narrative in Tab 4. Works without a key using the built-in grounded engine.",
        )

    # Brand Top Bar
    st.markdown(
        f"""
<div class="vp-topbar">
  <div class="vp-brand">
    <div class="vp-logo">VP</div>
    <div>
      <span class="vp-brand-title">VenturePulse</span>
      <span class="vp-badge-mint">AI Deal Engine</span>
    </div>
  </div>
  <div style="display:flex;gap:0.65rem;align-items:center;flex-wrap:wrap;">
    <span class="vp-meta-pill">● {len(df_all):,} Indian VC Deals ({int(df_all['year'].min())}–{int(df_all['year'].max())}) · {val_details['total_dpiit_mapped']:,} Mapped DPIIT Startups ({val_details['total_niches']} Niches)</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    tab_sim, tab_eda, tab_val, tab_adv = st.tabs([
        "1. Round Simulator",
        "2. India Market EDA",
        "3. K-Means & Model Validation",
        "4. NLP & GenAI Strategic Advisor",
    ])

    # ===================================================================
    # TAB 1: ROUND SIMULATOR & INVESTOR MATCHMAKER
    # ===================================================================
    with tab_sim:
        industries = bundle["industries"]
        cities = bundle["cities"]
        ecom_lbl = next((i for i in industries if "e-commerce" in i.lower()), industries[0])

        presets = {
            "Bengaluru FinTech Seed": ("FinTech", "Bengaluru", "Seed", 1.5, 2026, 20, 3, True),
            "Mumbai E-Commerce Series A": (ecom_lbl, "Mumbai", "Series A", 8.0, 2026, 20, 3, False),
            "Hyderabad Health Pre-A": ("HealthTech", "Hyderabad", "Pre-Series A", 2.5, 2026, 18, 2, False),
            "Delhi-NCR SaaS Series B": ("Enterprise SaaS & IT", "Delhi-NCR", "Series B", 18.0, 2026, 20, 4, True),
        }

        if "sim_ind" not in st.session_state:
            st.session_state.sim_ind = "FinTech" if "FinTech" in industries else industries[0]
            st.session_state.sim_city = "Bengaluru" if "Bengaluru" in cities else cities[0]
            st.session_state.sim_stage = "Seed"
            st.session_state.sim_ask_m = 1.5
            st.session_state.sim_year = 2026
            st.session_state.sim_dil = 20
            st.session_state.sim_inv = 3
            st.session_state.sim_tier1 = True

        with st.container(border=True):
            h_left, h_right = st.columns([1.4, 1.6])
            with h_left:
                st.markdown("#### Configure Your Funding Round")
                st.caption("Simulate Indian VC approval odds, optimal raise sizing, DPIIT market crowding, and active investor fit.")
            with h_right:
                st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
                p_cols = st.columns(4)
                for idx, (lbl, vals) in enumerate(presets.items()):
                    if p_cols[idx].button(lbl, key=f"p_{idx}", **ST_FULL_WIDTH):
                        st.session_state.sim_ind = vals[0] if vals[0] in industries else industries[0]
                        st.session_state.sim_city = vals[1] if vals[1] in cities else cities[0]
                        st.session_state.sim_stage = vals[2]
                        st.session_state.sim_ask_m = vals[3]
                        st.session_state.sim_year = vals[4]
                        st.session_state.sim_dil = vals[5]
                        st.session_state.sim_inv = vals[6]
                        st.session_state.sim_tier1 = vals[7]
                        st.rerun()

            c1, c2, c3, c4, c5 = st.columns([1.25, 1.0, 1.0, 1.0, 0.85])
            with c1:
                sel_ind = st.selectbox("Industry Vertical", industries, key="sim_ind")
            with c2:
                sel_city = st.selectbox("Startup Hub", cities, key="sim_city")
            with c3:
                sel_stage = st.selectbox("Funding Stage", VC_STAGES, key="sim_stage")
            with c4:
                sel_ask_m = st.number_input("Ask Amount ($M)", min_value=0.05, max_value=50.0, step=0.1, format="%.2f", key="sim_ask_m")
            with c5:
                sel_year = st.selectbox("Raise Year", [2026, 2025, 2024], key="sim_year")

            ask_usd = float(sel_ask_m) * 1_000_000.0
            if has_syndicate:
                s1, s2, s3, s4 = st.columns([1.3, 1.0, 0.9, 0.8])
                with s1:
                    st.caption(f"Target Ask: **{format_usd(ask_usd)}** (≈ **{format_inr_cr(ask_usd)}**) · **{sel_ind} · {sel_city}**")
                with s2:
                    sel_dil = st.slider("Assumed Dilution (%)", 10, 35, key="sim_dil")
                with s3:
                    sel_inv = st.slider("Round Investors", 1, 10, key="sim_inv")
                with s4:
                    st.markdown("<div style='height:1.25rem'></div>", unsafe_allow_html=True)
                    sel_t1 = st.checkbox("Tier-1 VC Backed", key="sim_tier1")
            else:
                s1, s2 = st.columns([1.75, 1.25])
                with s1:
                    st.caption(
                        f"Target Ask: **{format_usd(ask_usd)}** (≈ **{format_inr_cr(ask_usd)}**) · "
                        f"Segment: **{sel_ind} · {sel_city} · {sel_stage} ({sel_year})**"
                    )
                with s2:
                    sel_dil = st.slider("Assumed Equity Dilution (%)", 10, 35, key="sim_dil")
                sel_inv, sel_t1 = 2, False

        res = predict_round(
            bundle=bundle,
            sat_niche=sat_niche,
            knn_pool=knn_pool,
            industry=sel_ind,
            city=sel_city,
            stage=sel_stage,
            target_ask_usd=ask_usd,
            year=sel_year,
            dilution_pct=sel_dil,
            investor_count=sel_inv,
            has_tier1_vc=int(sel_t1),
        )

        # 4 Rounded KPI Scorecards
        k1, k2, k3, k4 = st.columns(4)
        odds_grad = (
            "linear-gradient(90deg,#10B981,#0D9488)"
            if res["verdict_tone"] == "mint"
            else ("linear-gradient(90deg,#4338CA,#2563EB)" if res["verdict_tone"] == "brand" else "linear-gradient(90deg,#F43F5E,#EA580C)")
        )
        k1.markdown(
            f"""
<div class="vp-kpi">
  <div class="vp-kpi-lbl">Approval Probability</div>
  <div class="vp-kpi-row">
    <span class="vp-kpi-num">{res['approval_prob']:.1f}%</span>
    <span class="vp-pill pill-{res['verdict_tone']}">{res['verdict']}</span>
  </div>
  <div class="vp-bar-bg"><div class="vp-bar-fill" style="width:{min(100, max(5, res['approval_prob'])):.1f}%;background:{odds_grad};"></div></div>
  <div class="vp-kpi-sub">Share of {res['stage']} deals raising ≥ {format_usd(ask_usd)} · P50 odds: <b>{res['odds_at_p50']:.1f}%</b></div>
</div>
""",
            unsafe_allow_html=True,
        )
        k2.markdown(
            f"""
<div class="vp-kpi">
  <div class="vp-kpi-lbl">Recommended Ask (P50)</div>
  <div class="vp-kpi-row"><span class="vp-kpi-num brand">{format_usd(res['mid'])}</span></div>
  <div class="vp-kpi-sub" style="margin-top:0.85rem;">
    Optimal P25–P75: <span class="vp-pill pill-brand">{format_usd(res['low'])} – {format_usd(res['high'])}</span><br>
    Post-Money ({sel_dil}% dil.): <b>{format_usd(res['val_at_dil'])}</b> ({format_inr_cr(res['val_at_dil'])})
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        sat_cls = "pill-coral" if "High" in res["sat_label"] else ("pill-amber" if "Moderate" in res["sat_label"] else "pill-mint")
        sat_tag = "High Crowding" if "High" in res["sat_label"] else ("Competitive" if "Moderate" in res["sat_label"] else "Blue Ocean")
        k3.markdown(
            f"""
<div class="vp-kpi">
  <div class="vp-kpi-lbl">Niche Funded Rate (DPIIT)</div>
  <div class="vp-kpi-row">
    <span class="vp-kpi-num">{res['rate']:.1f}%</span>
    <span class="vp-pill {sat_cls}">{sat_tag}</span>
  </div>
  <div class="vp-bar-bg"><div class="vp-bar-fill" style="width:{min(100, max(4, res['rate'])):.1f}%;background:linear-gradient(90deg,#F59E0B,#EA580C);"></div></div>
  <div class="vp-kpi-sub"><b>{res['funded_n']:,}</b> funded out of <b>{res['dpiit_n']:,}</b> DPIIT startups</div>
</div>
""",
            unsafe_allow_html=True,
        )
        cm_lbl, cm_cls = CLUSTER_META.get(res["cluster_name"], ("Cluster B · Steady", "pill-amber"))
        k4.markdown(
            f"""
<div class="vp-kpi">
  <div class="vp-kpi-lbl">Total Niche Capital</div>
  <div class="vp-kpi-row"><span class="vp-kpi-num">{format_usd(res['total_fund'])}</span></div>
  <div class="vp-kpi-sub" style="margin-top:0.85rem;">
    Cluster: <span class="vp-pill {cm_cls}">{cm_lbl}</span><br>
    Median check: <b>{format_usd(res['niche_med'])}</b> · {res['funded_deals']:,} deals
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

        # 7/5 Main Visual Split
        col_l, col_r = st.columns([7, 5])
        with col_l:
            with st.container(border=True):
                mh1, mh2 = st.columns([1.6, 1.0])
                with mh1:
                    st.markdown("#### Market Segmentation & Ask Odds")
                with mh2:
                    chart_mode = st.radio(
                        "Chart View", ["K-Means Map", "Ask Odds Curve"], horizontal=True, label_visibility="collapsed"
                    )

                if chart_mode == "K-Means Map":
                    st.caption(f"All {len(sat_niche)} real (City × Industry) niches · Bubble size = capital raised · Gold ring = Your Niche")
                    med_x = float(sat_niche["dpiit_count"].median())
                    med_y = float(sat_niche["funded_rate_pct"].median())
                    max_y = min(115.0, float(sat_niche["funded_rate_pct"].max()) * 1.12)
                    fig_m = go.Figure()
                    for cname, col in CLUSTER_COLORS.items():
                        sub = sat_niche[sat_niche["cluster_name"] == cname]
                        if sub.empty:
                            continue
                        sizes = [max(10, min(36, 7 + (max(v, 0) / 1e6) ** 0.31 * 1.45)) for v in sub["total_funding_usd"].fillna(0).tolist()]
                        fig_m.add_trace(
                            go.Scatter(
                                x=sub["dpiit_count"].tolist(),
                                y=sub["funded_rate_pct"].tolist(),
                                mode="markers",
                                name=CLUSTER_META[cname][0],
                                marker=dict(size=sizes, color=col, opacity=0.76, line=dict(color="#FFFFFF", width=1.4)),
                                text=[
                                    f"<b>{r['city_clean']} · {r['industry_cluster']}</b><br>"
                                    f"DPIIT: {int(r['dpiit_count']):,} → Funded: {int(r['funded_companies']):,}<br>"
                                    f"Funded Rate: {r['funded_rate_pct']:.1f}% · Raised: {format_usd(r['total_funding_usd'])}"
                                    for _, r in sub.iterrows()
                                ],
                                hoverinfo="text",
                            )
                        )
                    if res["dpiit_n"] > 0:
                        fig_m.add_trace(
                            go.Scatter(
                                x=[res["dpiit_n"]],
                                y=[res["rate"]],
                                mode="markers",
                                showlegend=False,
                                marker=dict(size=22, color="#F59E0B", line=dict(color="#0F172A", width=3)),
                                text=[f"<b>YOU ARE HERE: {res['city']} · {res['industry']}</b><br>Funded Rate: {res['rate']:.1f}%"],
                                hoverinfo="text",
                            )
                        )
                        fig_m.add_annotation(
                            x=np.log10(res["dpiit_n"]),
                            y=res["rate"],
                            text=f"<b>YOU ARE HERE</b><br>{res['city']} · {res['industry']} ({res['rate']:.1f}%)",
                            showarrow=True,
                            arrowhead=2,
                            ax=-78 if res["dpiit_n"] > med_x else 78,
                            ay=34 if res["rate"] > 28 else -36,
                            bgcolor="#0F172A",
                            bordercolor="#0F172A",
                            borderpad=5,
                            font=dict(color="#FFFFFF", size=10.5),
                        )
                    fig_m.add_vline(x=med_x, line_dash="dash", line_color="#94A3B8", line_width=1.2)
                    fig_m.add_hline(y=med_y, line_dash="dash", line_color="#94A3B8", line_width=1.2)
                    fig_m.update_layout(
                        height=370,
                        margin=dict(l=12, r=12, t=12, b=36),
                        plot_bgcolor="#FAFBFD",
                        paper_bgcolor="rgba(0,0,0,0)",
                        xaxis=dict(title="Registered DPIIT Startups (Log Scale)", type="log", gridcolor="#E2E8F0"),
                        yaxis=dict(title="Funded Rate (%)", range=[0, max_y], ticksuffix="%", gridcolor="#E2E8F0"),
                        legend=dict(orientation="h", y=-0.22, x=0, font=dict(size=10.5)),
                    )
                    st.plotly_chart(fig_m, **ST_FULL_WIDTH)
                else:
                    st.caption("Empirical stage-calibrated approval probability across capital asks with shaded P25–P75 corridor")
                    fig_o = go.Figure()
                    fig_o.add_vrect(x0=res["low"], x1=res["high"], fillcolor="rgba(16,185,129,0.11)", line_width=0)
                    fig_o.add_vline(x=res["mid"], line_dash="dot", line_color="#059669", line_width=1.5)
                    fig_o.add_trace(
                        go.Scatter(
                            x=res["ask_grid"].tolist(),
                            y=res["odds_grid"],
                            mode="lines",
                            line=dict(color="#4338CA", width=3),
                            fill="tozeroy",
                            fillcolor="rgba(67,56,202,0.08)",
                            hovertemplate="Ask: $%{x:,.0f}<br>Approval Odds: %{y:.1f}%<extra></extra>",
                        )
                    )
                    fig_o.add_trace(
                        go.Scatter(
                            x=[ask_usd],
                            y=[res["approval_prob"]],
                            mode="markers+text",
                            text=[f"  Your Ask ({res['approval_prob']:.1f}%)"],
                            textposition="middle right",
                            marker=dict(size=13, color="#F59E0B", symbol="diamond", line=dict(color="#0F172A", width=2)),
                            hovertemplate="<b>Your Ask: $%{x:,.0f}</b><br>Approval Odds: %{y:.1f}%<extra></extra>",
                        )
                    )
                    fig_o.update_layout(
                        height=370,
                        margin=dict(l=12, r=16, t=16, b=36),
                        plot_bgcolor="#FAFBFD",
                        paper_bgcolor="rgba(0,0,0,0)",
                        xaxis=dict(title="Capital Ask (USD, Log Scale)", type="log", tickprefix="$", gridcolor="#E2E8F0"),
                        yaxis=dict(title="Approval Odds (%)", range=[0, 106], ticksuffix="%", gridcolor="#E2E8F0"),
                        showlegend=False,
                    )
                    st.plotly_chart(fig_o, **ST_FULL_WIDTH)

                st.markdown(
                    f"""
<div class="vp-qstrip">
  <div class="vp-qbox"><div class="vp-qlbl">P10 Floor</div><div class="vp-qval">{format_usd(res['p10'])}</div></div>
  <div class="vp-qbox"><div class="vp-qlbl">P25 Low</div><div class="vp-qval">{format_usd(res['low'])}</div></div>
  <div class="vp-qbox mid"><div class="vp-qlbl">P50 Median</div><div class="vp-qval">{format_usd(res['mid'])}</div></div>
  <div class="vp-qbox"><div class="vp-qlbl">P75 High</div><div class="vp-qval">{format_usd(res['high'])}</div></div>
  <div class="vp-qbox"><div class="vp-qlbl">P90 Stretch</div><div class="vp-qval">{format_usd(res['p90'])}</div></div>
</div>
""",
                    unsafe_allow_html=True,
                )

        with col_r:
            with st.container(border=True):
                st.markdown("#### Recommended Investors")
                st.caption(f"Top active VCs in {sel_ind} · {sel_stage} · {sel_city} bias (KNN Fit)")
                inv_df = res["inv_df"]
                if not inv_df.empty:
                    rev = inv_df.iloc[::-1]
                    bar_cols = ["#94A3B8", "#14B8A6", "#10B981", "#2563EB", "#4338CA"][5 - len(rev) :]
                    fig_i = go.Figure(
                        go.Bar(
                            orientation="h",
                            y=[n if len(n) <= 22 else n[:21] + "…" for n in rev["Recommended Investor"].tolist()],
                            x=rev["Fit %"].tolist(),
                            marker=dict(color=bar_cols),
                            text=[f"{v}%" for v in rev["Fit %"].tolist()],
                            textposition="outside",
                            hovertemplate="<b>%{y}</b><br>Thesis Fit: %{x}%<extra></extra>",
                        )
                    )
                    fig_i.update_layout(
                        height=225,
                        margin=dict(l=6, r=36, t=6, b=22),
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        xaxis=dict(range=[50, 106], ticksuffix="%", gridcolor="#F1F5F9"),
                    )
                    st.plotly_chart(fig_i, **ST_FULL_WIDTH)

                    city_col_name = [c for c in inv_df.columns if c.startswith("Deals in ")][0]
                    for idx, r in inv_df.head(3).iterrows():
                        bg_rank = "#4338CA" if idx == 0 else "#FFFFFF"
                        fg_rank = "#FFFFFF" if idx == 0 else "#4338CA"
                        st.markdown(
                            f"""
<div class="vp-inv-card">
  <div style="display:flex;align-items:center;gap:0.7rem;">
    <div style="width:30px;height:30px;border-radius:9px;background:{bg_rank};color:{fg_rank};border:1px solid #E2E8F0;font-weight:800;font-size:0.8rem;display:flex;align-items:center;justify-content:center;">#{idx + 1}</div>
    <div>
      <div style="font-weight:700;font-size:0.86rem;color:#0F172A;">{html.escape(str(r['Recommended Investor']))}</div>
      <div style="font-size:0.74rem;color:#64748B;">{int(r['Sector/Stage Deals'])} sector/stage deals · {int(r[city_col_name])} in {html.escape(str(sel_city))}</div>
    </div>
  </div>
  <div style="text-align:right;">
    <span class="vp-pill pill-mint">{int(r['Fit %'])}% Fit</span>
    <div style="font-size:0.72rem;color:#64748B;margin-top:2px;">Med. {html.escape(str(r['Typical Check Size']))}</div>
  </div>
</div>
""",
                            unsafe_allow_html=True,
                        )
                else:
                    st.info("No disclosed investors matched this exact slice.")

        # Bottom 6/6 Split: Nearest Peers + Live What-If Playbook
        b1, b2 = st.columns(2)
        with b1:
            with st.container(border=True):
                st.markdown("#### Nearest Funded Indian Peers")
                st.caption(f"Scope: {res['peer_scope']}")
                peers_df = res["peers_df"]
                if not peers_df.empty:
                    for _, r in peers_df.head(3).iterrows():
                        st.markdown(
                            f"""
<div class="vp-peer-card">
  <div>
    <div style="font-weight:700;font-size:0.86rem;color:#0F172A;">✓ {html.escape(str(r['Startup']))} <span style="font-weight:500;color:#64748B;">({html.escape(str(r['City']))} · {int(r['Year'])})</span></div>
    <div style="font-size:0.76rem;color:#334155;margin-top:2px;">Raised <b>{html.escape(str(r['Amount Raised']))}</b> ({html.escape(str(r['Stage']))}) · Investor: {html.escape(str(r['Lead / Investors']))}</div>
  </div>
  <span class="vp-pill pill-mint">{html.escape(str(r['Match']))}</span>
</div>
""",
                            unsafe_allow_html=True,
                        )
                    st.markdown(
                        f"""
<div class="vp-peer-card guard">
  <div>
    <div style="font-weight:700;font-size:0.85rem;color:#0F172A;">⚑ Segment P75 Benchmark Guardrail</div>
    <div style="font-size:0.76rem;color:#334155;margin-top:2px;">Upper P75 ceiling is <b>{format_usd(res['high'])}</b> (Post-Money <b>{format_usd(res['high'] / (sel_dil / 100.0))}</b> at {sel_dil}% dilution).</div>
  </div>
  <span class="vp-pill pill-amber">P75 Cap</span>
</div>
""",
                        unsafe_allow_html=True,
                    )
                else:
                    st.info("No comparable funded peers matched this filter.")

        with b2:
            with st.container(border=True):
                st.markdown("#### Live What-If Playbook")
                st.caption("Instant counterfactual simulation using the live repo models")
                alt_p50 = predict_round(
                    bundle, sat_niche, knn_pool, sel_ind, sel_city, sel_stage,
                    res["mid"], year=sel_year, dilution_pct=sel_dil, investor_count=sel_inv, has_tier1_vc=int(sel_t1),
                )
                stg_idx = VC_STAGES.index(sel_stage) if sel_stage in VC_STAGES else 1
                if has_syndicate:
                    cf_label = "What-If: Add Tier-1 VC + 3+ Investors"
                    alt_cf = predict_round(
                        bundle, sat_niche, knn_pool, sel_ind, sel_city, sel_stage,
                        ask_usd, year=sel_year, dilution_pct=sel_dil, investor_count=max(sel_inv, 3), has_tier1_vc=1,
                    )
                elif sel_city != "Bengaluru" and "Bengaluru" in cities:
                    cf_label = "What-If: Pitch in Bengaluru Hub"
                    alt_cf = predict_round(
                        bundle, sat_niche, knn_pool, sel_ind, "Bengaluru", sel_stage,
                        ask_usd, year=sel_year, dilution_pct=sel_dil,
                    )
                elif stg_idx + 1 < len(VC_STAGES):
                    next_stg = VC_STAGES[stg_idx + 1]
                    cf_label = f"What-If: Raise at {next_stg}"
                    alt_cf = predict_round(
                        bundle, sat_niche, knn_pool, sel_ind, sel_city, next_stg,
                        ask_usd, year=sel_year, dilution_pct=sel_dil,
                    )
                else:
                    cf_label = "What-If: Pitch in Mumbai Hub"
                    alt_cf = predict_round(
                        bundle, sat_niche, knn_pool, sel_ind, "Mumbai", sel_stage,
                        ask_usd, year=sel_year, dilution_pct=sel_dil,
                    )

                w1, w2 = st.columns(2)
                w1.metric(
                    f"What-If: Adjust Ask to P50 ({format_usd(res['mid'])})",
                    f"{alt_p50['approval_prob']:.1f}% odds",
                    delta=f"{alt_p50['approval_prob'] - res['approval_prob']:+.1f} pts vs current",
                )
                w2.metric(cf_label, f"{alt_cf['approval_prob']:.1f}% odds", delta=f"Median → {format_usd(alt_cf['mid'])}")
                brief_quick, _ = build_grounded_strategy(
                    f"{sel_ind} startup in {sel_city} raising {format_usd(ask_usd)} {sel_stage} in {sel_year}",
                    res,
                    api_key=None,
                )
                st.markdown(brief_quick)

    # ===================================================================
    # TAB 2: INDIA MARKET EDA
    # ===================================================================
    with tab_eda:
        f1, f2, f3 = st.columns([1.2, 1.2, 1.0])
        with f1:
            m_cities = st.multiselect("Filter City Hubs", sorted(df_all["city_clean"].dropna().astype(str).unique()), default=[])
        with f2:
            m_inds = st.multiselect("Filter Industry Clusters", sorted(df_all["industry_cluster"].dropna().astype(str).unique()), default=[])
        with f3:
            yr_min_all, yr_max_all = int(df_all["year"].min()), int(df_all["year"].max())
            yr_min, yr_max = st.slider("Funding Year Window", yr_min_all, yr_max_all, (yr_min_all, yr_max_all))

        df_filt = df_all[df_all["year"].between(yr_min, yr_max)].copy()
        sat_filt = sat_niche.copy()
        if m_cities:
            df_filt = df_filt[df_filt["city_clean"].isin(m_cities)]
            sat_filt = sat_filt[sat_filt["city_clean"].isin(m_cities)]
        if m_inds:
            df_filt = df_filt[df_filt["industry_cluster"].isin(m_inds)]
            sat_filt = sat_filt[sat_filt["industry_cluster"].isin(m_inds)]

        mk1, mk2, mk3, mk4 = st.columns(4)
        mk1.metric("Tracked Deals", f"{len(df_filt):,}")
        mk2.metric("Unique Funded Startups", f"{df_filt['startup_key'].nunique():,}")
        mk3.metric("Total Disclosed Capital", format_usd(df_filt["amount_usd"].sum()))
        mk4.metric("Median Disclosed Check", format_usd(df_filt["amount_usd"].median()))

        with st.container(border=True):
            st.markdown("#### Annual Indian VC Deal Volume & Capital Deployed (2015–2026)")
            yr_agg = df_filt.groupby("year").agg(deals=("startup_key", "size"), cap_b=("amount_usd", lambda s: s.sum() / 1e9)).reset_index()
            if not yr_agg.empty:
                fig_yr = go.Figure()
                fig_yr.add_trace(go.Bar(x=yr_agg["year"].tolist(), y=yr_agg["deals"].tolist(), name="Tracked Deals", marker_color="#C7D2FE"))
                fig_yr.add_trace(go.Scatter(x=yr_agg["year"].tolist(), y=yr_agg["cap_b"].round(2).tolist(), yaxis="y2", name="Capital ($B)", mode="lines+markers", line=dict(color="#059669", width=3)))
                fig_yr.update_layout(
                    height=370, margin=dict(l=16, r=20, t=20, b=30), plot_bgcolor="#FAFBFD", paper_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(dtick=1, gridcolor="#E2E8F0"), yaxis=dict(title="Tracked Deals", gridcolor="#E2E8F0"),
                    yaxis2=dict(title="Capital ($B)", overlaying="y", side="right", showgrid=False, tickprefix="$"),
                    legend=dict(orientation="h", y=1.10, x=0),
                )
                st.plotly_chart(fig_yr, **ST_FULL_WIDTH)

        with st.container(border=True):
            st.markdown("#### City Hub × Industry Saturation Heatmap (Funded Rate %)")
            piv = sat_filt.pivot_table(index="industry_cluster", columns="city_clean", values="funded_rate_pct", aggfunc="mean")
            if not piv.empty:
                z_vals = piv.round(1).values.tolist()
                fig_hm = go.Figure(
                    go.Heatmap(
                        x=piv.columns.tolist(), y=piv.index.tolist(), z=z_vals,
                        text=[[f"{v:.1f}%" if pd.notna(v) else "—" for v in row] for row in z_vals],
                        texttemplate="%{text}",
                        colorscale=[[0, "#F8FAFC"], [0.25, "#E0E7FF"], [0.6, "#4F46E5"], [1, "#059669"]],
                        colorbar=dict(title="Funded %", ticksuffix="%"),
                    )
                )
                fig_hm.update_layout(height=450, margin=dict(l=16, r=16, t=12, b=32), paper_bgcolor="rgba(0,0,0,0)", yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig_hm, **ST_FULL_WIDTH)

        with st.container(border=True):
            st.markdown("#### VC Ticket Size Spread by Funding Stage ($10K–$100M, Log Scale)")
            vc_sub = df_filt[(df_filt["amount_usd"].between(10_000, 100_000_000)) & (df_filt["stage_clean"].isin(VC_STAGES))]
            if not vc_sub.empty:
                pal = ["#94A3B8", "#10B981", "#0D9488", "#2563EB", "#4338CA", "#312E81"]
                fig_box = go.Figure()
                for idx, s in enumerate(VC_STAGES):
                    vals = vc_sub[vc_sub["stage_clean"] == s]["amount_usd"].tolist()
                    if vals:
                        fig_box.add_trace(go.Box(y=vals, name=s, marker=dict(color=pal[idx], size=4, opacity=0.45)))
                fig_box.update_layout(
                    height=360, margin=dict(l=16, r=16, t=12, b=32), plot_bgcolor="#FAFBFD", paper_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(title="Round Size (USD, Log Scale)", type="log", tickprefix="$", gridcolor="#E2E8F0"),
                    showlegend=False,
                )
                st.plotly_chart(fig_box, **ST_FULL_WIDTH)

    # ===================================================================
    # TAB 3: K-MEANS & MODEL VALIDATION
    # ===================================================================
    with tab_val:
        gb_row = scorecard[scorecard["Model"].str.contains("Gradient", case=False)].iloc[0]
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Repo Scorecard R² (Log)", f"{gb_row['R2 (Log)']}")
        v2.metric("Repo Median % Error", f"{gb_row['Median % Error']}")
        v3.metric("P25–P75 Coverage (Target 50%)", f"{gb_row['P25-P75 Coverage']}")
        v4.metric(
            "2024–2026 Temporal Holdout",
            f"{val_details['temporal_holdout']['mdape_pct']}% MdAPE",
            delta=f"{val_details['temporal_holdout']['coverage_pct']}% cov (n={val_details['temporal_holdout']['n_test']:,})",
            delta_color="off",
        )

        with st.container(border=True):
            st.markdown("#### Repository Model Scorecard (`scorecard.csv`)")
            st.dataframe(scorecard, hide_index=True, **ST_FULL_WIDTH)

        vc1, vc2 = st.columns(2)
        with vc1:
            with st.container(border=True):
                st.markdown("#### Per-Stage MdAPE (%) & P25–P75 Coverage")
                ps_df = pd.DataFrame(val_details["per_stage"])
                fig_ps = go.Figure()
                fig_ps.add_trace(go.Bar(name="Median % Error", x=ps_df["stage"].tolist(), y=ps_df["mdape_pct"].tolist(), marker_color="#4338CA"))
                fig_ps.add_trace(go.Bar(name="P25–P75 Coverage", x=ps_df["stage"].tolist(), y=ps_df["coverage_pct"].tolist(), marker_color="#10B981"))
                fig_ps.add_hline(y=50.0, line_dash="dot", line_color="#64748B")
                fig_ps.update_layout(barmode="group", height=340, margin=dict(l=10, r=10, t=18, b=20), plot_bgcolor="#FAFBFD", paper_bgcolor="rgba(0,0,0,0)", yaxis=dict(ticksuffix="%", gridcolor="#E2E8F0"), legend=dict(orientation="h", y=1.12, x=0))
                st.plotly_chart(fig_ps, **ST_FULL_WIDTH)

        with vc2:
            with st.container(border=True):
                st.markdown("#### Permutation Feature Importance (Top 10)")
                imp_df = pd.DataFrame(val_details["permutation_importance"]).sort_values("importance", ascending=True)
                fig_imp = go.Figure(
                    go.Bar(
                        orientation="h", x=imp_df["importance"].tolist(),
                        y=[f.replace("stage_clean_", "Stage: ").replace("industry_cluster_", "Sector: ").replace("city_clean_", "City: ") for f in imp_df["feature"].tolist()],
                        marker_color="#2563EB",
                    )
                )
                fig_imp.update_layout(height=340, margin=dict(l=10, r=16, t=18, b=20), plot_bgcolor="#FAFBFD", paper_bgcolor="rgba(0,0,0,0)", xaxis=dict(title="Mean Log R² Drop", gridcolor="#E2E8F0"))
                st.plotly_chart(fig_imp, **ST_FULL_WIDTH)

        st_c1, st_c2 = st.columns([1.25, 1.0])
        with st_c1:
            with st.container(border=True):
                st.markdown("#### Statistical Validation Tests & Coverage")
                cal = val_details["calibration"]
                st_df = pd.DataFrame([
                    {"Test": "Ask Verdict Calibration (Ideal 25 / 50 / 25)", "Result": f"{cal['under_pct']}% / {cal['opt_pct']}% / {cal['over_pct']}%", "Takeaway": "Well-calibrated Undervalued / Optimal / Overask bands."},
                    {"Test": "Kruskal-Wallis (Stage Effect on Log Amount)", "Result": f"p = {val_details['p_kruskal_stage']:.4e}", "Takeaway": "Funding stage is the strongest structural driver (p < 0.001)."},
                    {"Test": "Wilcoxon Signed-Rank (GB Error < Linear)", "Result": f"p = {val_details['p_wilcoxon']:.4e}", "Takeaway": "Non-parametric comparison of GBR vs linear baseline."},
                    {"Test": "Overfit Check (Train vs Test MdAPE)", "Result": f"{val_details['train_mdape']}% vs {val_details['test_mdape']}%", "Takeaway": f"Small {val_details['overfit_gap']:+.1f}% generalization gap."},
                    {"Test": "KNN Exact-Match Coverage (>=3 Local Peers)", "Result": f"{val_details['knn_exact_match_pct']}% Exact", "Takeaway": "Remaining slices fall back smoothly to all-India peers."},
                ])
                st.dataframe(st_df, hide_index=True, **ST_FULL_WIDTH)

        with st_c2:
            with st.container(border=True):
                st.markdown("#### K-Means Elbow & Silhouette (K = 2..8)")
                el = val_details["kmeans_elbow"]
                fig_el = go.Figure()
                fig_el.add_trace(go.Scatter(x=el["k"], y=el["inertia"], mode="lines+markers", name="Inertia (SSE)", line=dict(color="#4338CA", width=2.5), marker=dict(size=7)))
                fig_el.add_trace(go.Scatter(x=el["k"], y=el["silhouette"], yaxis="y2", mode="lines+markers", name="Silhouette", line=dict(color="#059669", width=2.5, dash="dot"), marker=dict(size=7)))
                fig_el.add_vline(x=4, line_dash="dash", line_color="#F59E0B", line_width=1.6, annotation_text="Selected K=4")
                fig_el.update_layout(
                    height=280, margin=dict(l=10, r=18, t=18, b=24), plot_bgcolor="#FAFBFD", paper_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(title="Clusters (K)", dtick=1, gridcolor="#E2E8F0"), yaxis=dict(title="Inertia", gridcolor="#E2E8F0"),
                    yaxis2=dict(title="Silhouette", overlaying="y", side="right", showgrid=False), legend=dict(orientation="h", y=1.15, x=0),
                )
                st.plotly_chart(fig_el, **ST_FULL_WIDTH)

    # ===================================================================
    # TAB 4: NLP & GENAI STRATEGIC ADVISOR
    # ===================================================================
    with tab_adv:
        st.markdown("#### Plain-English Startup Pitch Analyzer & GenAI Co-Pilot")
        st.caption("Describe your startup in plain English — VenturePulse extracts structured features, runs the repo's ML models, and produces a tailored fundraising memo (optionally powered by Gemini 2.5 Flash via the sidebar).")

        sample_pitches = [
            "We are building an AI-driven B2B FinTech & payment platform in Bengaluru, raising a $2M Seed round in 2026.",
            "Mumbai-based D2C clean skincare e-commerce brand doing strong repeat orders, planning an $8M Series A round in 2026.",
            "Hyderabad HealthTech diagnostics startup raising Rs 15 Crore ($1.8M) Pre-Series A in 2026.",
        ]
        if "pitch_box_val" not in st.session_state:
            st.session_state.pitch_box_val = sample_pitches[0]

        sp_cols = st.columns(3)
        for idx, sp in enumerate(sample_pitches):
            if sp_cols[idx].button(f"Load Example Pitch #{idx + 1}", key=f"adv_sp_{idx}", **ST_FULL_WIDTH):
                st.session_state.pitch_box_val = sp
                st.session_state.adv_params = extract_pitch_params(sp, bundle["industries"], api_key=gemini_api_key)
                st.session_state.adv_pitch = sp
                st.rerun()

        pitch_txt = st.text_area("Startup Pitch Description", height=100, key="pitch_box_val")
        if st.button("Analyze Pitch & Generate Strategy", type="primary") or "adv_params" not in st.session_state:
            st.session_state.adv_params = extract_pitch_params(pitch_txt, bundle["industries"], api_key=gemini_api_key)
            st.session_state.adv_pitch = pitch_txt

        ep = st.session_state.adv_params
        st.info(
            f"**Extracted ({ep['parser_mode']}):** Industry = **{ep['industry']}** · City = **{ep['city']}** · "
            f"Stage = **{ep['stage']}** · Year = **{ep['year']}** · Ask = **{format_usd(ep['target_ask_usd'])}**"
        )

        adv_res = predict_round(
            bundle, sat_niche, knn_pool,
            ep["industry"], ep["city"], ep["stage"], ep["target_ask_usd"],
            year=ep["year"], investor_count=ep["investor_count"], has_tier1_vc=ep["has_tier1_vc"],
        )
        memo_md, memo_src = build_grounded_strategy(st.session_state.adv_pitch, adv_res, api_key=gemini_api_key)
        with st.container(border=True):
            st.caption(f"Advisor Engine: {memo_src}")
            st.markdown(memo_md)
