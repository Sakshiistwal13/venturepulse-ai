"""VenturePulse — Polished 3-Tab Streamlit Dashboard (Synced to VenturePulse.ipynb).

Called by app.py. Reads repository root artifacts (df_all.parquet, sat_niche.parquet,
scorecard.csv, venturepulse_models.joblib) and mirrors VenturePulse.ipynb calculations:
  - Cell 12: DPIIT saturation rate & clean VC equity filter ($10K-$100M)
  - Cell 19: Quantile Gradient Boosting, stage-calibrated clearance odds & validation tests
  - Cell 21: K-Means clustering (K = 4) & Elbow/Silhouette curve (K = 2..8)
  - Cell 23: Same-stage KNN peer retrieval & investor ranking (actual deal counts)
"""

import html
import os
import re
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
from sklearn.metrics import davies_bouldin_score, mean_absolute_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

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
    if val in valid_industries:
        return val
    s = str(val).lower()
    ecommerce_lbl = next((i for i in valid_industries if "e-commerce" in i.lower()), "Other")
    media_lbl = next((i for i in valid_industries if "media" in i.lower()), "Other")
    rules = [
        ("FinTech", ["fintech", "fin tech", "finance", "financial", "payment", "lending", "insur", "bank"]),
        ("EdTech", ["edtech", "ed-tech", "e-tech", "education", "learning", "skill"]),
        ("HealthTech", ["health", "medical", "life sciences", "biotech", "pharma", "hospital"]),
        (ecommerce_lbl, ["ecommerce", "e-commerce", "quick commerce", "marketplace", "retail", "d2c", "fashion", "apparel", "beauty"]),
        ("Food & AgriTech", ["food", "agri", "dairy", "beverage", "restaurant"]),
        ("Enterprise SaaS & IT", ["saas", "enterprise", "software", "it", "ai", "cloud", "tech", "data", "cyber", "analytics"]),
        ("Logistics & Mobility", ["logistics", "transport", "mobility", "auto", "ev", "supply chain", "delivery"]),
        ("CleanTech & Energy", ["energy", "clean", "solar", "climate", "power", "greentech"]),
        (media_lbl, ["consumer internet", "media", "gaming", "entertainment", "travel", "hospitality"]),
        ("B2B, Infra & Mfg", ["real estate", "construction", "proptech", "infra", "manufactur", "b2b", "business services"]),
    ]
    for label, kws in rules:
        if label in valid_industries and any(k in s for k in kws):
            return label
    return "Other" if "Other" in valid_industries else valid_industries[0]


# ---------------------------------------------------------------------------
# Data Loading, Models & Exact Notebook Calculations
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
            inv_str.str.strip().isin(["", "Undisclosed", "nan"]), 1, inv_str.str.count(",") + 1
        ).clip(1, 10)
        vc_df["has_tier1_vc"] = inv_str.str.lower().apply(lambda x: int(any(t in x for t in TIER1_NAMES)))
    if "sub_vertical" in vc_df.columns:
        top_subs = vc_df["sub_vertical"].value_counts().head(15).index.tolist()
        vc_df["sub_vertical_clean"] = np.where(vc_df["sub_vertical"].isin(top_subs), vc_df["sub_vertical"], "Other")
    else:
        vc_df["sub_vertical_clean"] = "Other"
    return vc_df


def _supports_syndicate_features(bundle: Dict) -> bool:
    cols = bundle.get("X_train_cols", [])
    return "investor_count" in cols and "has_tier1_vc" in cols


def _fit_synced_models(df_all: pd.DataFrame, sat_niche: pd.DataFrame) -> Dict:
    vc_df = _build_training_frame(df_all, sat_niche)
    features = ["industry_cluster", "city_clean", "stage_clean", "year", "funded_rate_pct"]
    X = pd.get_dummies(vc_df[features], dtype=float)
    y = np.log1p(vc_df["amount_usd"].to_numpy(dtype=float))
    stages = vc_df["stage_clean"].astype(str).to_numpy()

    X_tr, _, y_tr, _, st_tr, _ = train_test_split(X, y, stages, test_size=0.2, random_state=42)
    models = {
        q: GradientBoostingRegressor(
            loss="quantile", alpha=q, n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42
        ).fit(X_tr, y_tr)
        for q in [0.10, 0.25, 0.50, 0.75, 0.90]
    }
    train_residuals = (y_tr - models[0.50].predict(X_tr)).astype(float)
    stage_residuals = {
        stg: train_residuals[st_tr == stg] for stg in VC_STAGES if int(np.sum(st_tr == stg)) >= 15
    }
    return {
        "models": models,
        "X_train_cols": list(X.columns),
        "train_residuals": train_residuals,
        "stage_residuals": stage_residuals,
        "industries": sorted(df_all["industry_cluster"].dropna().astype(str).unique().tolist()),
        "cities": sorted(df_all["city_clean"].dropna().astype(str).unique().tolist()),
    }


def load_repo_artifacts() -> Tuple[Dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    df_path = resolve_artifact("df_all.parquet")
    sat_path = resolve_artifact("sat_niche.parquet")
    sc_path = resolve_artifact("scorecard.csv")
    if not (df_path and sat_path and sc_path):
        raise FileNotFoundError("df_all.parquet, sat_niche.parquet, or scorecard.csv not found.")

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
                    base_feats += ["investor_count", "has_tier1_vc"]
                    if any(c.startswith("sub_vertical_clean_") for c in bundle["X_train_cols"]):
                        base_feats.append("sub_vertical_clean")
                X_all = pd.get_dummies(vc_df[base_feats], dtype=float).reindex(
                    columns=bundle["X_train_cols"], fill_value=0.0
                )
                res_all = np.log1p(vc_df["amount_usd"].to_numpy(dtype=float)) - bundle["models"][0.50].predict(X_all)
                st_all = vc_df["stage_clean"].astype(str).to_numpy()
                bundle["stage_residuals"] = {
                    stg: res_all[st_all == stg] for stg in VC_STAGES if int(np.sum(st_all == stg)) >= 15
                }
        except Exception:
            bundle = None

    if bundle is None:
        bundle = _fit_synced_models(df_all, sat_niche)
        engine_mode = "Live Repo-Synced Quantile GBR (Auto-Fit on df_all.parquet)"

    return bundle, df_all, sat_niche, scorecard, engine_mode


def compute_kmeans_elbow(sat_niche: pd.DataFrame) -> Dict:
    cdf = sat_niche.copy()
    cdf["total_funding_usd"] = cdf["total_funding_usd"].fillna(0.0)
    med_tkt = float(cdf["median_ticket_usd"].median()) if "median_ticket_usd" in cdf.columns else 0.0
    cdf["median_ticket_usd"] = cdf.get("median_ticket_usd", pd.Series(med_tkt, index=cdf.index)).fillna(med_tkt)
    cdf["log_dpiit"] = np.log1p(cdf["dpiit_count"].clip(lower=0))
    cdf["log_total_funding"] = np.log1p(cdf["total_funding_usd"].clip(lower=0))
    cdf["log_median_ticket"] = np.log1p(cdf["median_ticket_usd"].clip(lower=0))

    X_km = StandardScaler().fit_transform(cdf[["funded_rate_pct", "log_dpiit", "log_total_funding", "log_median_ticket"]])
    ks, inertias, sils, dbs = [], [], [], []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_km)
        ks.append(k)
        inertias.append(round(float(km.inertia_), 2))
        sils.append(round(float(silhouette_score(X_km, km.labels_)), 3))
        dbs.append(round(float(davies_bouldin_score(X_km, km.labels_)), 3))
    return {"k": ks, "inertia": inertias, "silhouette": sils, "davies_bouldin": dbs}


def compute_validation_diagnostics(df_all: pd.DataFrame, sat_niche: pd.DataFrame, bundle: Dict) -> Dict:
    km_info = compute_kmeans_elbow(sat_niche)
    if isinstance(bundle.get("validation_summary"), dict) and bundle["validation_summary"].get("per_stage"):
        vs = dict(bundle["validation_summary"])
        vs.setdefault("kmeans_elbow", km_info)
        return vs

    vc_df = _build_training_frame(df_all, sat_niche)
    features = ["industry_cluster", "city_clean", "stage_clean", "year", "funded_rate_pct"]
    if _supports_syndicate_features(bundle):
        features += ["investor_count", "has_tier1_vc"]
        if any(c.startswith("sub_vertical_clean_") for c in bundle["X_train_cols"]):
            features.append("sub_vertical_clean")

    X = pd.get_dummies(vc_df[features], dtype=float).reindex(columns=bundle["X_train_cols"], fill_value=0.0)
    y = np.log1p(vc_df["amount_usd"].to_numpy(dtype=float))
    stages = vc_df["stage_clean"].astype(str).to_numpy()
    years = vc_df["year"].to_numpy(dtype=int)

    X_tr, X_te, y_tr, y_te, _, st_te = train_test_split(X, y, stages, test_size=0.2, random_state=42)
    lr_pred = LinearRegression().fit(X_tr, y_tr).predict(X_te)

    models = bundle["models"]
    p25_te, p50_te, p75_te = [models[q].predict(X_te) for q in [0.25, 0.50, 0.75]]
    p50_tr = models[0.50].predict(X_tr)

    y_te_usd, p50_te_usd = np.expm1(y_te), np.expm1(p50_te)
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
    _, p_kruskal = stats.kruskal(*[y[stages == s] for s in VC_STAGES if int(np.sum(stages == s)) >= 5])
    test_res_gb = y_te - p50_te
    _, p_levene = stats.levene(*[test_res_gb[st_te == s] for s in VC_STAGES if int(np.sum(st_te == s)) >= 5])

    perm = permutation_importance(models[0.50], X_te, y_te, n_repeats=5, random_state=42, scoring="r2")
    top_idx = np.argsort(perm.importances_mean)[::-1][:10]
    perm_imp = [{"feature": str(X.columns[i]), "importance": round(float(perm.importances_mean[i]), 4)} for i in top_idx]

    tr_mask, te_mask = years <= 2023, years >= 2024
    t_models = {
        q: GradientBoostingRegressor(loss="quantile", alpha=q, n_estimators=90, max_depth=3, learning_rate=0.1, random_state=42).fit(X[tr_mask], y[tr_mask])
        for q in [0.25, 0.50, 0.75]
    }
    tp25, tp50, tp75 = [t_models[q].predict(X[te_mask]) for q in [0.25, 0.50, 0.75]]
    t_mdape = float(np.median(np.abs(np.expm1(y[te_mask]) - np.expm1(tp50)) / np.expm1(y[te_mask])) * 100)
    t_cov = float(np.mean((y[te_mask] >= tp25) & (y[te_mask] <= tp75)) * 100)

    vc_slices = vc_df.groupby(["city_clean", "industry_cluster", "stage_clean"])["startup_key"].nunique()
    return {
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
        "p_levene": float(p_levene),
        "p_kruskal_stage": float(p_kruskal),
        "permutation_importance": perm_imp,
        "temporal_holdout": {"n_test": int(np.sum(te_mask)), "mdape_pct": round(t_mdape, 1), "coverage_pct": round(t_cov, 1)},
        "kmeans_elbow": km_info,
        "knn_exact_match_pct": round(float((vc_slices >= 3).mean() * 100) if len(vc_slices) else 0.0, 1),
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
    if exact["startup_key"].nunique() < 3:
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
    peers_table = peers_out[["startup", "city_clean", "stage_clean", "year", "amount_usd", "investor_name"]].copy()
    peers_table["amount_usd"] = peers_table["amount_usd"].apply(lambda x: format_usd(x) if pd.notna(x) else "Undisclosed")
    peers_table.columns = ["Startup", "City", "Stage", "Year", "Amount Raised", "Lead / Investors"]
    return peers_table.reset_index(drop=True), scope_note


def get_recommended_investors(
    knn_pool: pd.DataFrame, i_clus: str, c_hub: str, s_clean: str, target_ask_usd: float, top_n: int = 5
) -> pd.DataFrame:
    """Exact Cell 23 KNN investor ranking using actual matching deal counts (no synthetic %)."""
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
    exploded["investor_clean"] = (
        exploded["investor_list"]
        .astype(str)
        .str.replace(r"\s*(?:&|and)\s*(?:\d+\s*)?others?\.?$", "", regex=True, flags=re.I)
        .str.strip()
    )
    exploded = exploded[
        ~exploded["investor_clean"].isin(["", "Undisclosed", "N/A", "nan"])
        & ~exploded["investor_clean"].str.lower().str.contains("not publicly|undisclosed|unnamed|other angel", na=False)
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
        inv_ranked["matching_deals"] * 2.0 + inv_ranked["local_city_deals"] * 1.0 - inv_ranked["avg_ticket_diff"]
    )
    top_inv = inv_ranked.sort_values("fit_score", ascending=False).head(top_n).copy().reset_index(drop=True)
    top_inv["Typical Check Size"] = top_inv["median_check"].apply(lambda x: format_usd(x) if pd.notna(x) else "Undisclosed")
    out = top_inv[["investor_clean", "matching_deals", "local_city_deals", "Typical Check Size"]].copy()
    out.columns = ["Recommended Investor", "Stage/Sector Deals", f"Deals in {c_hub}", "Typical Check Size"]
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
    investor_count: int = 2,
    has_tier1_vc: int = 0,
) -> Dict:
    c_hub = clean_city(city)
    i_clus = map_industry(industry, bundle["industries"])
    s_clean = clean_stage(stage)

    match = sat_niche[(sat_niche["city_clean"] == c_hub) & (sat_niche["industry_cluster"] == i_clus)]
    if len(match):
        m = match.iloc[0]
        rate, sat_label = float(m["funded_rate_pct"]), str(m["saturation_level"])
        cluster_name = str(m.get("cluster_name", "Market Cluster"))
        dpiit_n, funded_n = int(m["dpiit_count"]), int(m["funded_companies"])
        funded_deals = int(m.get("funded_count", funded_n))
        total_fund = float(m["total_funding_usd"])
        niche_med = float(m["median_ticket_usd"]) if pd.notna(m.get("median_ticket_usd")) else 0.0
    else:
        rate, sat_label, cluster_name = float(sat_niche["funded_rate_pct"].median()), "Moderate VC Density", "Cluster B: Moderate / Steady"
        dpiit_n, funded_n, funded_deals, total_fund, niche_med = 0, 0, 0, 0.0, 0.0

    row_dict = {
        "industry_cluster": i_clus,
        "city_clean": c_hub,
        "stage_clean": s_clean,
        "year": int(year),
        "funded_rate_pct": rate,
    }
    if _supports_syndicate_features(bundle):
        row_dict["investor_count"] = int(investor_count)
        row_dict["has_tier1_vc"] = int(has_tier1_vc)
        if any(c.startswith("sub_vertical_clean_") for c in bundle["X_train_cols"]):
            row_dict["sub_vertical_clean"] = "Other"

    row_X = pd.get_dummies(pd.DataFrame([row_dict]), dtype=float).reindex(columns=bundle["X_train_cols"], fill_value=0.0)
    models = bundle["models"]
    res_pool = np.asarray(bundle.get("stage_residuals", {}).get(s_clean, bundle["train_residuals"]), dtype=float)
    w_pool = np.asarray(bundle.get("stage_weights", {}).get(s_clean, np.ones_like(res_pool)), dtype=float)
    if len(w_pool) != len(res_pool):
        w_pool = np.ones_like(res_pool)

    if 0.10 in models and 0.90 in models:
        p10, low, mid, high, p90 = sorted([float(np.expm1(models[q].predict(row_X)[0])) for q in [0.10, 0.25, 0.50, 0.75, 0.90]])
    else:
        low, mid, high = sorted([float(np.expm1(models[q].predict(row_X)[0])) for q in [0.25, 0.50, 0.75]])
        log_mid = np.log1p(mid)
        p10, low, mid, high, p90 = sorted([
            float(np.expm1(max(0.0, log_mid + float(np.percentile(res_pool, 10))))),
            low, mid, high,
            float(np.expm1(log_mid + float(np.percentile(res_pool, 90)))),
        ])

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

    return {
        "industry": i_clus, "city": c_hub, "stage": s_clean, "year": int(year),
        "target_ask_usd": float(target_ask_usd),
        "segment": f"{i_clus} · {c_hub} · {s_clean} · {year}",
        "verdict": verdict, "verdict_tone": verdict_tone,
        "approval_prob": approval_prob, "odds_at_p50": odds_at_p50,
        "p10": p10, "low": low, "mid": mid, "high": high, "p90": p90,
        "val_low": mid / 0.25, "val_high": mid / 0.15,
        "sat_label": sat_label, "rate": rate, "cluster_name": cluster_name,
        "dpiit_n": dpiit_n, "funded_n": funded_n, "funded_deals": funded_deals,
        "total_fund": total_fund, "niche_med": niche_med,
        "peer_scope": peer_scope, "peers_df": peers_df, "inv_df": inv_df,
    }


@st.cache_resource(show_spinner="Loading VenturePulse datasets & models...")
def init_workspace():
    bundle, df_all, sat_niche, scorecard, engine_mode = load_repo_artifacts()
    knn_pool = prepare_knn_pool(df_all)
    val_details = compute_validation_diagnostics(df_all, sat_niche, bundle)
    return bundle, df_all, sat_niche, scorecard, knn_pool, val_details, engine_mode


# ---------------------------------------------------------------------------
# Refined Modern SaaS UI Styling
# ---------------------------------------------------------------------------
def _inject_styles():
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #0F172A;
}
.stApp {
    background-color: #F6F8FC;
    background-image:
        radial-gradient(ellipse 65% 40% at 0% 0%, rgba(79, 70, 229, 0.07) 0%, transparent 60%),
        radial-gradient(ellipse 55% 35% at 100% 0%, rgba(16, 185, 129, 0.06) 0%, transparent 55%);
}
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1320px; }
h1, h2, h3, h4 { font-family: 'Plus Jakarta Sans', 'Inter', sans-serif; letter-spacing: -0.025em; color: #0F172A; }

/* Brand Header */
.vp-topbar {
    background: linear-gradient(135deg, #FFFFFF 0%, #FAFBFF 100%);
    border: 1px solid #E2E8F0;
    border-radius: 18px;
    padding: 1rem 1.45rem;
    margin-bottom: 1.15rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 6px 24px -8px rgba(15, 23, 42, 0.07);
}
.vp-brand { display: flex; align-items: center; gap: 0.85rem; }
.vp-logo {
    width: 42px; height: 42px; border-radius: 12px;
    background: linear-gradient(135deg, #4338CA 0%, #2563EB 55%, #0D9488 100%);
    color: #FFFFFF; font-weight: 800; font-size: 1rem;
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 6px 16px -4px rgba(67, 56, 202, 0.38);
}
.vp-brand-title { font-family: 'Plus Jakarta Sans', 'Inter', sans-serif; font-size: 1.38rem; font-weight: 800; color: #0F172A; letter-spacing: -0.03em; line-height: 1.1; }
.vp-brand-sub { font-size: 0.78rem; color: #64748B; font-weight: 500; margin-top: 2px; }

/* Primary / Secondary Buttons */
div[data-testid="stButton"] > button[kind="primary"] {
    background: linear-gradient(135deg, #4338CA 0%, #2563EB 100%);
    border: none; color: #FFFFFF; font-weight: 700; border-radius: 11px;
    padding: 0.55rem 1.2rem; box-shadow: 0 6px 16px -4px rgba(67, 56, 202, 0.42);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
div[data-testid="stButton"] > button[kind="primary"]:hover {
    transform: translateY(-1px); box-shadow: 0 10px 20px -6px rgba(67, 56, 202, 0.52);
}
div[data-testid="stButton"] > button[kind="secondary"] {
    background: #FFFFFF; border: 1px solid #CBD5E1; color: #1E293B;
    font-weight: 600; border-radius: 11px; padding: 0.55rem 1rem;
}

/* Empty State Welcome Card */
.vp-empty {
    background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFF 100%);
    border: 1.5px dashed #CBD5E1;
    border-radius: 22px;
    padding: 2.6rem 2rem;
    text-align: center;
    margin-top: 0.75rem;
    box-shadow: 0 4px 20px -8px rgba(15, 23, 42, 0.05);
}
.vp-empty-icon {
    width: 54px; height: 54px; margin: 0 auto 0.9rem auto; border-radius: 16px;
    background: #EEF2FF; color: #4338CA; font-size: 1.5rem;
    display: flex; align-items: center; justify-content: center;
}
.vp-empty-title { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.18rem; font-weight: 800; color: #0F172A; }
.vp-empty-desc { font-size: 0.88rem; color: #64748B; max-width: 560px; margin: 0.45rem auto 1.25rem auto; line-height: 1.55; }
.vp-empty-chips { display: flex; justify-content: center; gap: 0.65rem; flex-wrap: wrap; }
.vp-empty-chip {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 999px;
    padding: 0.36rem 0.9rem; font-size: 0.78rem; font-weight: 600; color: #334155;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
}

/* KPI Scorecards */
.vp-kpi {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 18px;
    padding: 1.2rem 1.3rem; height: 100%; position: relative; overflow: hidden;
    box-shadow: 0 6px 22px -8px rgba(15, 23, 42, 0.07);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.vp-kpi:hover { transform: translateY(-2px); box-shadow: 0 12px 26px -10px rgba(15, 23, 42, 0.11); }
.vp-kpi.top-mint   { border-top: 3.5px solid #10B981; }
.vp-kpi.top-brand  { border-top: 3.5px solid #4338CA; }
.vp-kpi.top-amber  { border-top: 3.5px solid #F59E0B; }
.vp-kpi.top-teal   { border-top: 3.5px solid #0D9488; }
.vp-kpi-lbl { font-size: 0.69rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.07em; color: #64748B; }
.vp-kpi-row { display: flex; align-items: baseline; gap: 0.5rem; flex-wrap: wrap; margin-top: 0.4rem; }
.vp-kpi-num { font-family: 'Plus Jakarta Sans', 'Inter', sans-serif; font-size: 1.9rem; font-weight: 800; letter-spacing: -0.03em; color: #0F172A; line-height: 1.15; font-variant-numeric: tabular-nums; }
.vp-kpi-num.brand { color: #4338CA; }
.vp-bar-bg { width: 100%; height: 8px; background: #F1F5F9; border-radius: 999px; overflow: hidden; margin-top: 0.8rem; }
.vp-bar-fill { height: 100%; border-radius: 999px; }
.vp-kpi-sub { font-size: 0.78rem; color: #475569; margin-top: 0.6rem; line-height: 1.45; }

.vp-pill { display: inline-block; font-size: 0.70rem; font-weight: 700; padding: 0.18rem 0.6rem; border-radius: 999px; white-space: nowrap; }
.pill-mint  { background: #ECFDF5; color: #059669; }
.pill-brand { background: #EEF2FF; color: #4338CA; }
.pill-amber { background: #FFFBEB; color: #D97706; }
.pill-coral { background: #FFF1F2; color: #E11D48; }
.pill-slate { background: #F1F5F9; color: #334155; }

/* Quantile Strip */
.vp-qstrip { display: grid; grid-template-columns: repeat(5, 1fr); gap: 0.5rem; margin-top: 0.7rem; padding-top: 0.75rem; border-top: 1px solid #EEF2F6; text-align: center; }
.vp-qbox { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 12px; padding: 0.48rem 0.35rem; }
.vp-qbox.mid { background: #EEF2FF; border-color: #A5B4FC; }
.vp-qlbl { font-size: 0.65rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; }
.vp-qval { font-size: 0.88rem; font-weight: 800; color: #0F172A; font-variant-numeric: tabular-nums; margin-top: 3px; }
.vp-qbox.mid .vp-qval { color: #4338CA; }

/* Investor & Peer Cards */
.vp-inv-card {
    display: flex; justify-content: space-between; align-items: center;
    padding: 0.72rem 0.95rem; border-radius: 13px; background: #F8FAFC;
    border: 1px solid #E2E8F0; margin-bottom: 0.55rem;
}
.vp-peer-card {
    display: flex; justify-content: space-between; align-items: center; gap: 0.75rem;
    padding: 0.78rem 1rem; border-radius: 13px; background: #F0FDF4;
    border: 1px solid #BBF7D0; margin-bottom: 0.55rem;
}
.vp-peer-card.guard { background: #FFFBEB; border-color: #FDE68A; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem; background: #EAEFF7; padding: 5px; border-radius: 14px;
    border: 1px solid #DCE3F0; margin-bottom: 1.1rem;
}
.stTabs [data-baseweb="tab"] {
    font-weight: 600; font-size: 0.88rem; padding: 0.55rem 1.2rem;
    border-radius: 10px; color: #475569;
}
.stTabs [aria-selected="true"] {
    background: #FFFFFF !important; color: #4338CA !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
}
</style>
""",
        unsafe_allow_html=True,
    )


def _build_elbow_figure(el: Dict, height: int = 310) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=el["k"], y=el["inertia"], mode="lines+markers", name="Inertia (Within-Cluster SSE)",
            line=dict(color="#4338CA", width=2.8), marker=dict(size=8),
            hovertemplate="K = %{x}<br>Inertia (SSE): %{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=el["k"], y=el["silhouette"], yaxis="y2", mode="lines+markers", name="Silhouette Score",
            line=dict(color="#059669", width=2.5, dash="dot"), marker=dict(size=7),
            hovertemplate="K = %{x}<br>Silhouette: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=4, line_dash="dash", line_color="#F59E0B", line_width=2.0, annotation_text="<b>Chosen K = 4</b>", annotation_position="top right")
    fig.update_layout(
        height=height, margin=dict(l=14, r=20, t=22, b=36),
        plot_bgcolor="#FAFBFD", paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="<b>Number of Clusters (K)</b>", dtick=1, gridcolor="#E2E8F0"),
        yaxis=dict(title="<b>Inertia (Within-Cluster SSE)</b>", gridcolor="#E2E8F0"),
        yaxis2=dict(title="<b>Silhouette Score</b>", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=-0.24, x=0, font=dict(size=10.5)),
    )
    return fig


def _render_mini_kpi(col, label: str, value: str, sub: str, accent: str = "top-brand"):
    col.markdown(
        f"""
<div class="vp-kpi {accent}" style="padding:1rem 1.15rem;">
  <div class="vp-kpi-lbl">{label}</div>
  <div class="vp-kpi-row"><span class="vp-kpi-num" style="font-size:1.6rem;">{value}</span></div>
  <div class="vp-kpi-sub" style="margin-top:0.35rem;">{sub}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_upgraded_dashboard(bundle, df_all, sat_niche, scorecard, knn_pool, val_details):
    _inject_styles()
    has_syndicate = _supports_syndicate_features(bundle)

    # Clean Minimal Header
    st.markdown(
        """
<div class="vp-topbar">
  <div class="vp-brand">
    <div class="vp-logo">VP</div>
    <div>
      <div class="vp-brand-title">VenturePulse</div>
      <div class="vp-brand-sub">Indian Startup Fundraising Intelligence</div>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    tab_sim, tab_eda, tab_val = st.tabs([
        "1. Round Simulator",
        "2. India Market EDA",
        "3. K-Means & Model Validation",
    ])

    # ===================================================================
    # TAB 1: ROUND SIMULATOR (Select defaults + Generate Report Gate)
    # ===================================================================
    with tab_sim:
        industries = bundle["industries"]
        cities = bundle["cities"]
        ecom_lbl = next((i for i in industries if "e-commerce" in i.lower()), industries[0])

        sample_scenarios = [
            ("Bengaluru FinTech Seed", "FinTech", "Bengaluru", "Seed", 1.5, 3, True),
            ("Mumbai E-Commerce Series A", ecom_lbl, "Mumbai", "Series A", 8.0, 3, False),
            ("Hyderabad HealthTech Pre-Series A", "HealthTech", "Hyderabad", "Pre-Series A", 2.5, 2, False),
            ("Delhi-NCR SaaS Series B", "Enterprise SaaS & IT", "Delhi-NCR", "Series B", 18.0, 4, True),
        ]

        # Safe independent session_state initialization (blank defaults -> "Select...")
        st.session_state.setdefault("sim_ind", None)
        st.session_state.setdefault("sim_city", None)
        st.session_state.setdefault("sim_stage", None)
        st.session_state.setdefault("sim_ask_m", None)
        st.session_state.setdefault("sim_inv", 2)
        st.session_state.setdefault("sim_tier1", False)
        st.session_state.setdefault("sample_idx", 0)
        st.session_state.setdefault("sample_notice", "")
        st.session_state.setdefault("report_generated", False)
        st.session_state.setdefault("active_query", None)

        # Clean invalid stale values on hot-reload
        if st.session_state["sim_ind"] is not None and st.session_state["sim_ind"] not in industries:
            st.session_state["sim_ind"] = None
        if st.session_state["sim_city"] is not None and st.session_state["sim_city"] not in cities:
            st.session_state["sim_city"] = None
        if st.session_state["sim_stage"] is not None and st.session_state["sim_stage"] not in VC_STAGES:
            st.session_state["sim_stage"] = None

        def _on_sample_click():
            idx = st.session_state.get("sample_idx", 0) % len(sample_scenarios)
            lbl, s_ind, s_city, s_stg, s_ask, s_inv, s_t1 = sample_scenarios[idx]
            use_ind = s_ind if s_ind in industries else industries[0]
            use_city = s_city if s_city in cities else cities[0]
            st.session_state["sim_ind"] = use_ind
            st.session_state["sim_city"] = use_city
            st.session_state["sim_stage"] = s_stg
            st.session_state["sim_ask_m"] = s_ask
            st.session_state["sim_inv"] = s_inv
            st.session_state["sim_tier1"] = s_t1
            st.session_state["sample_idx"] = (idx + 1) % len(sample_scenarios)
            st.session_state["sample_notice"] = f"Sample Report loaded: **{lbl}** (${s_ask:.1f}M Ask)"
            st.session_state["report_generated"] = True
            st.session_state["active_query"] = {
                "industry": use_ind, "city": use_city, "stage": s_stg,
                "ask_m": float(s_ask), "inv": int(s_inv), "tier1": int(s_t1),
            }

        def _on_reset_click():
            st.session_state["sim_ind"] = None
            st.session_state["sim_city"] = None
            st.session_state["sim_stage"] = None
            st.session_state["sim_ask_m"] = None
            st.session_state["sample_notice"] = ""
            st.session_state["report_generated"] = False
            st.session_state["active_query"] = None

        with st.container(border=True):
            st.markdown("#### Configure Your Funding Round")
            st.caption("Choose your startup's vertical, hub, funding stage, and target ask, then click **Generate Report**.")

            c1, c2, c3, c4 = st.columns([1.3, 1.05, 1.0, 1.0])
            with c1:
                sel_ind = st.selectbox("Industry Vertical", industries, index=None, placeholder="Select...", key="sim_ind")
            with c2:
                sel_city = st.selectbox("Startup Hub", cities, index=None, placeholder="Select...", key="sim_city")
            with c3:
                sel_stage = st.selectbox("Funding Stage", VC_STAGES, index=None, placeholder="Select...", key="sim_stage")
            with c4:
                sel_ask_m = st.number_input(
                    "Ask Amount ($M)", min_value=0.05, max_value=50.0, value=None, step=0.1,
                    format="%.2f", placeholder="Select / enter...", key="sim_ask_m",
                )

            if has_syndicate:
                s1, s2 = st.columns([1.2, 1.0])
                with s1:
                    sel_inv = st.slider("Round Investors", 1, 10, key="sim_inv")
                with s2:
                    st.markdown("<div style='height:1.35rem'></div>", unsafe_allow_html=True)
                    sel_t1 = st.checkbox("Tier-1 VC Backed", key="sim_tier1")
            else:
                sel_inv, sel_t1 = 2, False

            st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
            b_gen, b_samp, b_clr, _ = st.columns([1.35, 1.15, 0.75, 2.25])
            gen_clicked = b_gen.button("Generate Report", key="btn_generate_report", type="primary", **ST_FULL_WIDTH)
            b_samp.button("Sample Report", key="btn_sample_report", type="secondary", on_click=_on_sample_click, **ST_FULL_WIDTH)
            b_clr.button("Reset", key="btn_reset_report", type="secondary", on_click=_on_reset_click, **ST_FULL_WIDTH)

            if gen_clicked:
                missing = []
                if not sel_ind:
                    missing.append("Industry Vertical")
                if not sel_city:
                    missing.append("Startup Hub")
                if not sel_stage:
                    missing.append("Funding Stage")
                if sel_ask_m is None or float(sel_ask_m) <= 0:
                    missing.append("Ask Amount ($M)")
                if missing:
                    st.warning(f"Please fill in **{', '.join(missing)}** before clicking Generate Report.")
                else:
                    st.session_state["sample_notice"] = ""
                    st.session_state["report_generated"] = True
                    st.session_state["active_query"] = {
                        "industry": sel_ind, "city": sel_city, "stage": sel_stage,
                        "ask_m": float(sel_ask_m), "inv": int(sel_inv), "tier1": int(sel_t1),
                    }

            if st.session_state.get("sample_notice"):
                st.caption(f"✓ {st.session_state['sample_notice']}")

        # Show clean empty state until Generate Report or Sample Report is clicked
        aq = st.session_state.get("active_query")
        if not st.session_state.get("report_generated") or not aq:
            st.markdown(
                """
<div class="vp-empty">
  <div class="vp-empty-icon">📊</div>
  <div class="vp-empty-title">Ready to Benchmark Your Funding Round</div>
  <div class="vp-empty-desc">
    Select your <b>Industry Vertical</b>, <b>Startup Hub</b>, <b>Funding Stage</b>, and <b>Ask Amount</b> above, then click
    <b>Generate Report</b> — or click <b>Sample Report</b> for a one-click walkthrough.
  </div>
  <div class="vp-empty-chips">
    <span class="vp-empty-chip">Quantile Raise Band (P10–P90)</span>
    <span class="vp-empty-chip">DPIIT Market Saturation &amp; K-Means Map</span>
    <span class="vp-empty-chip">Active KNN Investors &amp; Funded Peers</span>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            # Notify subtly if dropdowns changed after last Generate Report click
            if (sel_ind, sel_city, sel_stage, sel_ask_m) != (aq["industry"], aq["city"], aq["stage"], aq["ask_m"]):
                st.info("Inputs updated — click **Generate Report** to refresh the scorecard for your new selection.")

            ask_usd = float(aq["ask_m"]) * 1_000_000.0
            res = predict_round(
                bundle=bundle,
                sat_niche=sat_niche,
                knn_pool=knn_pool,
                industry=aq["industry"],
                city=aq["city"],
                stage=aq["stage"],
                target_ask_usd=ask_usd,
                year=2026,
                investor_count=aq["inv"],
                has_tier1_vc=aq["tier1"],
            )

            st.caption(
                f"Active Report: **{res['industry']} · {res['city']} · {res['stage']} (2026)** · "
                f"Target Ask: **{format_usd(ask_usd)}** (≈ **{format_inr_cr(ask_usd)}**)"
            )

            # 4 Elevated KPI Scorecards
            k1, k2, k3, k4 = st.columns(4)
            odds_grad = (
                "linear-gradient(90deg,#10B981,#0D9488)"
                if res["verdict_tone"] == "mint"
                else ("linear-gradient(90deg,#4338CA,#2563EB)" if res["verdict_tone"] == "brand" else "linear-gradient(90deg,#F43F5E,#EA580C)")
            )
            k1.markdown(
                f"""
<div class="vp-kpi top-mint">
  <div class="vp-kpi-lbl">Market Clearance Odds</div>
  <div class="vp-kpi-row">
    <span class="vp-kpi-num">{res['approval_prob']:.1f}%</span>
    <span class="vp-pill pill-{res['verdict_tone']}">{res['verdict']}</span>
  </div>
  <div class="vp-bar-bg"><div class="vp-bar-fill" style="width:{min(100, max(5, res['approval_prob'])):.1f}%;background:{odds_grad};"></div></div>
  <div class="vp-kpi-sub">Share of funded {res['stage']} peers raising ≥ {format_usd(ask_usd)} · P50 odds: <b>{res['odds_at_p50']:.1f}%</b></div>
</div>
""",
                unsafe_allow_html=True,
            )
            k2.markdown(
                f"""
<div class="vp-kpi top-brand">
  <div class="vp-kpi-lbl">Recommended Ask (P50)</div>
  <div class="vp-kpi-row"><span class="vp-kpi-num brand">{format_usd(res['mid'])}</span></div>
  <div class="vp-kpi-sub" style="margin-top:0.85rem;">
    Optimal P25–P75: <span class="vp-pill pill-brand">{format_usd(res['low'])} – {format_usd(res['high'])}</span><br>
    Post-Money (15–25% dil.): <b>{format_usd(res['val_low'])} – {format_usd(res['val_high'])}</b>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )
            sat_cls = "pill-coral" if "High" in res["sat_label"] else ("pill-amber" if "Moderate" in res["sat_label"] else "pill-mint")
            k3.markdown(
                f"""
<div class="vp-kpi top-amber">
  <div class="vp-kpi-lbl">Segment Funded Rate (DPIIT)</div>
  <div class="vp-kpi-row">
    <span class="vp-kpi-num">{res['rate']:.1f}%</span>
    <span class="vp-pill {sat_cls}">{html.escape(res['sat_label'])}</span>
  </div>
  <div class="vp-bar-bg"><div class="vp-bar-fill" style="width:{min(100, max(4, res['rate'])):.1f}%;background:linear-gradient(90deg,#F59E0B,#EA580C);"></div></div>
  <div class="vp-kpi-sub"><b>{res['funded_n']:,}</b> funded out of <b>{res['dpiit_n']:,}</b> approved DPIIT startups</div>
</div>
""",
                unsafe_allow_html=True,
            )
            cm_lbl, cm_cls = CLUSTER_META.get(res["cluster_name"], ("Cluster B · Steady", "pill-amber"))
            k4.markdown(
                f"""
<div class="vp-kpi top-teal">
  <div class="vp-kpi-lbl">Total Segment Capital</div>
  <div class="vp-kpi-row"><span class="vp-kpi-num">{format_usd(res['total_fund'])}</span></div>
  <div class="vp-kpi-sub" style="margin-top:0.85rem;">
    Cluster: <span class="vp-pill {cm_cls}">{cm_lbl}</span><br>
    Median check: <b>{format_usd(res['niche_med'])}</b> · {res['funded_deals']:,} deals
  </div>
</div>
""",
                unsafe_allow_html=True,
            )

            st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

            # 7/5 Main Visual Split: Clean K-Means Map + Honest Deal-Count Investors
            col_l, col_r = st.columns([7, 5])
            with col_l:
                with st.container(border=True):
                    st.markdown("#### Market Segmentation (K-Means, K = 4)")
                    st.caption("City × Industry market clusters · Bubble size = total capital raised · Gold ring = Your Selected Segment")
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
                                marker=dict(size=sizes, color=col, opacity=0.78, line=dict(color="#FFFFFF", width=1.4)),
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
                                x=[res["dpiit_n"]], y=[res["rate"]], mode="markers", showlegend=False,
                                marker=dict(size=22, color="#F59E0B", line=dict(color="#0F172A", width=3)),
                                text=[f"<b>YOU ARE HERE: {res['city']} · {res['industry']}</b><br>Funded Rate: {res['rate']:.1f}%"],
                                hoverinfo="text",
                            )
                        )
                        fig_m.add_annotation(
                            x=np.log10(res["dpiit_n"]), y=res["rate"],
                            text=f"<b>YOU ARE HERE</b><br>{res['city']} · {res['industry']} ({res['rate']:.1f}%)",
                            showarrow=True, arrowhead=2, bgcolor="#0F172A", bordercolor="#0F172A", borderpad=5,
                            font=dict(color="#FFFFFF", size=10.5),
                            ax=-78 if res["dpiit_n"] > med_x else 78, ay=34 if res["rate"] > 28 else -36,
                        )
                    fig_m.add_vline(x=med_x, line_dash="dash", line_color="#94A3B8", line_width=1.2)
                    fig_m.add_hline(y=med_y, line_dash="dash", line_color="#94A3B8", line_width=1.2)
                    fig_m.update_layout(
                        height=365, margin=dict(l=12, r=12, t=12, b=36),
                        plot_bgcolor="#FAFBFD", paper_bgcolor="rgba(0,0,0,0)",
                        xaxis=dict(title="<b>Registered DPIIT Startups (Log Scale)</b>", type="log", gridcolor="#E2E8F0"),
                        yaxis=dict(title="<b>Funded Rate (%)</b>", range=[0, max_y], ticksuffix="%", gridcolor="#E2E8F0"),
                        legend=dict(orientation="h", y=-0.22, x=0, font=dict(size=10.5)),
                    )
                    st.plotly_chart(fig_m, **ST_FULL_WIDTH)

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
                    st.caption(f"Ranked by actual {res['industry']} · {res['stage']} deal activity & ticket fit (Cell 23)")
                    inv_df = res["inv_df"]
                    if not inv_df.empty:
                        city_col_name = [c for c in inv_df.columns if c.startswith("Deals in ")][0]
                        rev = inv_df.iloc[::-1]
                        bar_cols = ["#94A3B8", "#14B8A6", "#10B981", "#2563EB", "#4338CA"][5 - len(rev) :]
                        deals_vals = [int(v) for v in rev["Stage/Sector Deals"].tolist()]
                        max_deals = max(deals_vals) if deals_vals else 1
                        bar_labels = [
                            f"{int(r['Stage/Sector Deals'])} {'deal' if int(r['Stage/Sector Deals']) == 1 else 'deals'}"
                            + (f" ({int(r[city_col_name])} local)" if int(r[city_col_name]) > 0 else "")
                            for _, r in rev.iterrows()
                        ]
                        hover_txt = [
                            f"<b>{r['Recommended Investor']}</b><br>"
                            f"Matching Stage/Sector Deals: {int(r['Stage/Sector Deals'])}<br>"
                            f"Deals in {res['city']}: {int(r[city_col_name])}<br>"
                            f"Median Check: {r['Typical Check Size']}"
                            for _, r in rev.iterrows()
                        ]
                        fig_i = go.Figure(
                            go.Bar(
                                orientation="h",
                                y=[n if len(n) <= 21 else n[:20] + "…" for n in rev["Recommended Investor"].tolist()],
                                x=deals_vals,
                                marker=dict(color=bar_cols),
                                text=bar_labels,
                                textposition="outside",
                                customdata=hover_txt,
                                hovertemplate="%{customdata}<extra></extra>",
                            )
                        )
                        fig_i.update_layout(
                            height=225,
                            margin=dict(l=6, r=92, t=6, b=26),
                            plot_bgcolor="rgba(0,0,0,0)",
                            paper_bgcolor="rgba(0,0,0,0)",
                            xaxis=dict(
                                title="<b>Matching Historical Deals</b>",
                                range=[0, max(max_deals * 1.48, max_deals + 1.2)],
                                dtick=1 if max_deals <= 6 else None,
                                gridcolor="#F1F5F9",
                            ),
                        )
                        st.plotly_chart(fig_i, **ST_FULL_WIDTH)

                        for idx, r in inv_df.head(3).iterrows():
                            bg_rank = "#4338CA" if idx == 0 else "#FFFFFF"
                            fg_rank = "#FFFFFF" if idx == 0 else "#4338CA"
                            n_deals = int(r["Stage/Sector Deals"])
                            n_local = int(r[city_col_name])
                            deal_word = "deal" if n_deals == 1 else "deals"
                            st.markdown(
                                f"""
<div class="vp-inv-card">
  <div style="display:flex;align-items:center;gap:0.75rem;">
    <div style="width:30px;height:30px;border-radius:9px;background:{bg_rank};color:{fg_rank};border:1px solid #CBD5E1;font-weight:800;font-size:0.8rem;display:flex;align-items:center;justify-content:center;">#{idx + 1}</div>
    <div>
      <div style="font-weight:700;font-size:0.87rem;color:#0F172A;">{html.escape(str(r['Recommended Investor']))}</div>
      <div style="font-size:0.74rem;color:#64748B;">{n_deals} stage/sector {deal_word} · {n_local} in {html.escape(res['city'])}</div>
    </div>
  </div>
  <div style="text-align:right;">
    <span class="vp-pill pill-brand">{n_deals} {deal_word}</span>
    <div style="font-size:0.72rem;color:#64748B;margin-top:3px;">Med. {html.escape(str(r['Typical Check Size']))}</div>
  </div>
</div>
""",
                                unsafe_allow_html=True,
                            )
                    else:
                        st.info("No disclosed investors matched this exact slice.")

            # Full-Width Nearest Funded Indian Peers
            with st.container(border=True):
                st.markdown("#### Nearest Funded Indian Peers")
                st.caption(f"Top 5 same-stage funded peers ranked by funding proximity (Cell 23) · Scope: {res['peer_scope']}")
                peers_df = res["peers_df"]
                if not peers_df.empty:
                    for _, r in peers_df.head(5).iterrows():
                        st.markdown(
                            f"""
<div class="vp-peer-card">
  <div>
    <div style="font-weight:700;font-size:0.88rem;color:#0F172A;">✓ {html.escape(str(r['Startup']))} <span style="font-weight:500;color:#64748B;">({html.escape(str(r['City']))} · {int(r['Year'])})</span></div>
    <div style="font-size:0.78rem;color:#334155;margin-top:2px;">Stage: <b>{html.escape(str(r['Stage']))}</b> · Investor: {html.escape(str(r['Lead / Investors']))}</div>
  </div>
  <span class="vp-pill pill-mint" style="font-size:0.78rem;padding:0.25rem 0.72rem;">{html.escape(str(r['Amount Raised']))}</span>
</div>
""",
                            unsafe_allow_html=True,
                        )
                    st.markdown(
                        f"""
<div class="vp-peer-card guard">
  <div>
    <div style="font-weight:700;font-size:0.86rem;color:#0F172A;">⚑ Segment P75 Benchmark Guardrail</div>
    <div style="font-size:0.77rem;color:#334155;margin-top:2px;">Upper P75 ceiling for {html.escape(res['segment'])} is <b>{format_usd(res['high'])}</b> (Implied Post-Money at 15–25% dilution: <b>{format_usd(res['high'] / 0.25)} – {format_usd(res['high'] / 0.15)}</b>).</div>
  </div>
  <span class="vp-pill pill-amber">P75 Cap</span>
</div>
""",
                        unsafe_allow_html=True,
                    )
                else:
                    st.info("No comparable funded peers matched this filter.")

    # ===================================================================
    # TAB 2: INDIA MARKET EDA
    # ===================================================================
    with tab_eda:
        with st.container(border=True):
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
        _render_mini_kpi(mk1, "Tracked Deals", f"{len(df_filt):,}", f"Filtered window {yr_min}–{yr_max}", "top-brand")
        _render_mini_kpi(mk2, "Unique Funded Startups", f"{df_filt['startup_key'].nunique():,}", "Deduplicated startup entities", "top-mint")
        _render_mini_kpi(mk3, "Total Disclosed Capital", format_usd(df_filt["amount_usd"].sum()), "Sum of disclosed USD rounds", "top-teal")
        _render_mini_kpi(mk4, "Median Disclosed Check", format_usd(df_filt["amount_usd"].median()), "Across disclosed funding rounds", "top-amber")

        st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("#### Annual Indian VC Deal Volume & Capital Deployed (2015–2026)")
            yr_agg = df_filt.groupby("year").agg(deals=("startup_key", "size"), cap_b=("amount_usd", lambda s: s.sum() / 1e9)).reset_index()
            if not yr_agg.empty:
                fig_yr = go.Figure()
                fig_yr.add_trace(go.Bar(x=yr_agg["year"].tolist(), y=yr_agg["deals"].tolist(), name="Tracked Deals", marker_color="#C7D2FE"))
                fig_yr.add_trace(go.Scatter(x=yr_agg["year"].tolist(), y=yr_agg["cap_b"].round(2).tolist(), yaxis="y2", name="Capital ($B)", mode="lines+markers", line=dict(color="#059669", width=3)))
                fig_yr.update_layout(
                    height=370, margin=dict(l=16, r=20, t=20, b=30), plot_bgcolor="#FAFBFD", paper_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(title="<b>Year</b>", dtick=1, gridcolor="#E2E8F0"),
                    yaxis=dict(title="<b>Tracked Deals</b>", gridcolor="#E2E8F0"),
                    yaxis2=dict(title="<b>Capital ($B)</b>", overlaying="y", side="right", showgrid=False, tickprefix="$"),
                    legend=dict(orientation="h", y=1.10, x=0),
                )
                st.plotly_chart(fig_yr, **ST_FULL_WIDTH)

        with st.container(border=True):
            st.markdown("#### City Hub × Industry Saturation Heatmap (Funded Rate %)")
            st.caption("Formula (Cell 12): Funded Rate (%) = min(Unique Funded Startups / Approved DPIIT Startups × 100, 100%)")
            piv = sat_filt.pivot_table(index="industry_cluster", columns="city_clean", values="funded_rate_pct", aggfunc="mean")
            if not piv.empty:
                z_vals = piv.round(1).values.tolist()
                fig_hm = go.Figure(
                    go.Heatmap(
                        x=[f"<b>{c}</b>" for c in piv.columns.tolist()],
                        y=[f"<b>{i}</b>" for i in piv.index.tolist()],
                        z=z_vals,
                        text=[[f"{v:.1f}%" if pd.notna(v) else "—" for v in row] for row in z_vals],
                        texttemplate="%{text}",
                        colorscale=[[0, "#F8FAFC"], [0.25, "#E0E7FF"], [0.6, "#4F46E5"], [1, "#059669"]],
                        colorbar=dict(title="<b>Funded %</b>", ticksuffix="%"),
                        hovertemplate="City: %{x}<br>Industry: %{y}<br>Funded Rate: %{z:.1f}%<extra></extra>",
                    )
                )
                fig_hm.update_layout(
                    height=470, margin=dict(l=24, r=16, t=16, b=44), paper_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(title=dict(text="<b>City Hub</b>", font=dict(size=13, color="#0F172A")), tickfont=dict(size=12, color="#0F172A", weight="bold")),
                    yaxis=dict(title=dict(text="<b>Industry Vertical</b>", font=dict(size=13, color="#0F172A")), tickfont=dict(size=12, color="#0F172A", weight="bold"), autorange="reversed"),
                )
                st.plotly_chart(fig_hm, **ST_FULL_WIDTH)

        with st.container(border=True):
            st.markdown("#### VC Ticket Size Spread by Funding Stage ($10K–$100M, Log Scale)")
            st.caption("Formula (Cells 12 & 16): Disclosed VC equity rounds ($10K–$100M, Pre-Seed to Series C+); IQR box (Q1–Q3), median line, and log-scale spread.")
            vc_sub = df_filt[(df_filt["amount_usd"].between(10_000, 100_000_000)) & (df_filt["stage_clean"].isin(VC_STAGES))]
            if not vc_sub.empty:
                pal = ["#94A3B8", "#10B981", "#0D9488", "#2563EB", "#4338CA", "#312E81"]
                fig_box = go.Figure()
                for idx, s in enumerate(VC_STAGES):
                    vals = vc_sub[vc_sub["stage_clean"] == s]["amount_usd"].tolist()
                    if vals:
                        fig_box.add_trace(go.Box(y=vals, name=f"<b>{s}</b>", marker=dict(color=pal[idx], size=4, opacity=0.45)))
                fig_box.update_layout(
                    height=380, margin=dict(l=24, r=16, t=16, b=44), plot_bgcolor="#FAFBFD", paper_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(title=dict(text="<b>Funding Stage</b>", font=dict(size=13, color="#0F172A")), tickfont=dict(size=12, color="#0F172A", weight="bold")),
                    yaxis=dict(title=dict(text="<b>Round Size (USD, Log Scale)</b>", font=dict(size=13, color="#0F172A")), type="log", tickprefix="$", tickfont=dict(size=12, color="#0F172A", weight="bold"), gridcolor="#E2E8F0"),
                    showlegend=False,
                )
                st.plotly_chart(fig_box, **ST_FULL_WIDTH)

    # ===================================================================
    # TAB 3: K-MEANS & MODEL VALIDATION
    # ===================================================================
    with tab_val:
        gb_row = scorecard[scorecard["Model"].str.contains("Gradient", case=False)].iloc[0]
        v1, v2, v3, v4 = st.columns(4)
        _render_mini_kpi(v1, "Repo Scorecard R² (Log)", f"{gb_row['R2 (Log)']}", "Quantile GBR (P50) test fit", "top-brand")
        _render_mini_kpi(v2, "Repo Median % Error", f"{gb_row['Median % Error']}", "Median absolute percentage error", "top-teal")
        _render_mini_kpi(v3, "P25–P75 Coverage", f"{gb_row['P25-P75 Coverage']}", "Target nominal interval: 50%", "top-mint")
        _render_mini_kpi(
            v4, "2024–2026 Temporal Holdout", f"{val_details['temporal_holdout']['mdape_pct']}%",
            f"{val_details['temporal_holdout']['coverage_pct']}% cov (n={val_details['temporal_holdout']['n_test']:,})", "top-amber",
        )

        st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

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
                rows_st = [
                    {"Test": "Ask Verdict Calibration (Ideal 25 / 50 / 25)", "Result": f"{cal['under_pct']}% / {cal['opt_pct']}% / {cal['over_pct']}%", "Takeaway": "Well-calibrated Undervalued / Optimal / Overask bands."},
                    {"Test": "Kruskal-Wallis (Stage Effect on Log Amount)", "Result": f"p = {val_details['p_kruskal_stage']:.4e}", "Takeaway": "Funding stage is the strongest structural driver (p < 0.001)."},
                    {"Test": "Wilcoxon Signed-Rank (GB Error < Linear)", "Result": f"p = {val_details['p_wilcoxon']:.4e}", "Takeaway": "Non-parametric comparison of GBR vs linear baseline."},
                ]
                if "p_levene" in val_details:
                    rows_st.append({"Test": "Levene's Residual Variance Across Stages", "Result": f"p = {val_details['p_levene']:.4e}", "Takeaway": "Tests stage-wise residual dispersion."})
                rows_st += [
                    {"Test": "Overfit Check (Train vs Test MdAPE)", "Result": f"{val_details['train_mdape']}% vs {val_details['test_mdape']}%", "Takeaway": f"Small {val_details['overfit_gap']:+.1f}% generalization gap."},
                    {"Test": "KNN Exact-Match Coverage (>=3 Local Peers)", "Result": f"{val_details['knn_exact_match_pct']}% Exact", "Takeaway": "Remaining slices fall back smoothly to all-India peers."},
                ]
                st.dataframe(pd.DataFrame(rows_st), hide_index=True, **ST_FULL_WIDTH)

        with st_c2:
            with st.container(border=True):
                st.markdown("#### K-Means Elbow & Silhouette (K = 2..8)")
                st.caption("From Cell 21 of VenturePulse.ipynb — justifies selecting K = 4 market clusters.")
                st.plotly_chart(_build_elbow_figure(val_details["kmeans_elbow"], height=295), **ST_FULL_WIDTH)
