"""Streamlit Interactive App — Dublin Property Value & Transit Premium Engine."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MOD = ROOT / "models"

st.set_page_config(page_title="Dublin Property & Transit Value Engine", layout="wide")
st.title("Dublin Property Value & Transit Premium Engine")
st.caption("Official Irish Open Data: PSRA Property Price Register + TFI GTFS (Luas & Rail/DART) + CSO HPM09 & RIA02")


@st.cache_resource
def load_assets():
    model = joblib.load(MOD / "dublin_price_model.joblib")
    areas = json.loads((MOD / "area_lookup.json").read_text())
    meta = json.loads((MOD / "model_metadata.json").read_text())
    diag = json.loads((MOD / "residual_diagnosis.json").read_text())
    return model, areas, meta, diag


model, areas, meta, diag = load_assets()

tab_est, tab_diag = st.tabs(["Valuation & SHAP Drivers", "Residual Diagnosis (2025–2026 Holdout)"])

with tab_est:
    col1, col2, col3, col4 = st.columns(4)
    area_code = col1.selectbox(
        "Dublin Area / Postcode",
        sorted(areas.keys()),
        format_func=lambda k: f"{k} — {areas[k]['area_name']}",
    )
    sale_year = col2.slider("Sale Year", 2015, 2026, 2026)
    sale_month = col3.slider("Sale Month", 1, 12, 6)
    is_new = col4.toggle("New Build", value=False)

    info = areas[area_code]
    ym = f"{sale_year:04d}-{sale_month:02d}"
    hpm09_val = float(meta.get("hpm09_by_ym", {}).get(ym, meta.get("latest_hpm09_value", 180.2)))

    row = pd.DataFrame([{
        "sale_year": sale_year,
        "sale_month": sale_month,
        "is_new_build": int(is_new),
        "vat_exclusive": int(is_new),
        "has_eircode": 1,
        "lat": info["lat"],
        "lon": info["lon"],
        "dist_city_centre_km": info["dist_city_centre_km"],
        "nearest_luas_km": info["nearest_luas_km"],
        "nearest_rail_km": info["nearest_rail_km"],
        "transit_stops_2_5km": info["transit_stops_2_5km"],
        "daily_transit_trips_2_5km": info["daily_transit_trips_2_5km"],
        "area_code": area_code,
    }])

    raw_pred = float(model.predict(row)[0])
    if meta.get("target_mode") == "hpm09_detrended":
        pred_eur = float(np.exp(raw_pred) * hpm09_val)
    else:
        pred_eur = float(np.expm1(raw_pred))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("HPM09-Detrended Estimate", f"€{pred_eur:,.0f}", f"HPM09 ({ym}) = {hpm09_val:.1f}")
    m2.metric("2025+ Area Median", f"€{info['median_price_2025_plus']:,.0f}" if info["median_price_2025_plus"] else "N/A")
    m3.metric("Nearest Luas / Rail", f"{info['nearest_luas_km']:.1f} km / {info['nearest_rail_km']:.1f} km")
    m4.metric("Est. Gross Yield (Dublin Rent)", f"{info['est_gross_yield_pct']:.2f}%" if info["est_gross_yield_pct"] else "N/A")

    pre = model.named_steps["pre"]
    mdl = model.named_steps["model"]
    feat_names = meta["num_feats"] + list(pre.named_transformers_["cat"].get_feature_names_out(meta["cat_feats"]))
    X_enc = pre.transform(row)
    sv = shap.TreeExplainer(mdl).shap_values(X_enc)[0]
    shap_df = pd.DataFrame({"feature": feat_names, "shap_log_impact": sv})
    shap_df["abs"] = shap_df["shap_log_impact"].abs()
    top = shap_df.sort_values("abs", ascending=False).head(10).drop(columns=["abs"])

    st.subheader("Top 10 SHAP Contributions (HPM09-detrended log-price scale)")
    st.bar_chart(top.set_index("feature")["shap_log_impact"])

with tab_diag:
    st.subheader("Residual Diagnosis — Out-of-Time 2025–2026 Sales")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric(
        "Detrended Holdout R² (log)",
        f"{diag['detrended_xgb_r2_log']:.4f}",
        f"{diag['detrended_xgb_r2_log'] - diag['raw_xgb_r2_log']:+.4f} vs raw",
    )
    d2.metric(
        "Detrended Holdout MAE",
        f"€{diag['detrended_xgb_mae_eur']:,.0f}",
        f"€{diag['detrended_xgb_mae_eur'] - diag['raw_xgb_mae_eur']:+,.0f} vs raw",
        delta_color="inverse",
    )
    d3.metric(
        "Median Prediction Bias",
        f"€{diag['detrended_xgb_median_bias_eur']:+,.0f}",
        f"Raw bias was €{diag['raw_xgb_median_bias_eur']:+,.0f}",
    )
    d4.metric(
        "Unexplained Log Variance",
        f"{diag['unexplained_log_variance_pct']:.1f}%",
        f"P50 |err| €{diag['p50_abs_err_eur']:,.0f} · P90 €{diag['p90_abs_err_eur']:,.0f}",
    )

    c_left, c_right = st.columns([1.25, 1])
    with c_left:
        st.markdown("**Predicted vs Actual 2025–2026 Holdout Sales (Stratified Sample)**")
        sc_df = pd.DataFrame(diag["scatter_sample"])
        st.scatter_chart(sc_df, x="predicted", y="actual", color="area")
        st.markdown("**Global Top SHAP Drivers (Detrended XGBoost)**")
        g_shap = pd.DataFrame(meta["shap_top"]).set_index("feature")
        st.bar_chart(g_shap["mean_abs_shap"])

    with c_right:
        st.markdown("**Explicit Attribution of Omitted PPR Attributes**")
        for item in diag["omitted_ppr_attributes"]:
            st.warning(f"**{item['attribute']}:** {item['impact']}")

        fe = meta.get("fixed_effects_hedonic", {}).get("recent_2024_plus", {})
        if fe:
            st.info(
                f"**Within-Postcode Fixed-Effects Check (2024+):** Raw `<1.5km vs >4km` gap is "
                f"**+€{meta['fixed_effects_hedonic']['raw_uncontrolled_gap_eur']:,.0f}**, whereas controlling for postcode & year FE "
                f"estimates **{fe['pct_per_km']:+.2f}%/km** (`€{fe['implied_2_5km_closer_eur']:+,.0f}` per 2.5 km closer, "
                f"`t = {fe['log_model']['dist_t']}`)."
            )

    st.markdown("**Highest-Dispersion Postcodes (2025–2026 Holdout MAE)**")
    st.dataframe(pd.DataFrame(diag["highest_dispersion_areas"]), use_container_width=True, hide_index=True)
