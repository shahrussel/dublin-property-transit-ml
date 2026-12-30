# Dublin Property Value & Transit Premium Engine

A SQL, BI, econometrics, and interpretable ML project joining **4 official Irish public datasets**: **PSRA Property Price Register (`PPR-ALL.csv`)**, **Transport for Ireland GTFS (`Luas` + `Irish Rail / DART`)**, **CSO Residential Property Price Index (`HPM09.csv`)**, and **CSO / RTB Average Monthly Rent (`RIA02.csv`)**.

---

## Key Findings (Irish Open Data Through Dec 2026)

| Metric | Value |
|---|---:|
| Total Ireland PPR Sales Ingested | **827,016** |
| Dublin Sales (`County == 'Dublin'`, 2010–2026) | **259,102** *(230,943 matched = **89.1%** via Eircode + address regex)* |
| Full-Market-Price ML Dataset (`€50k–€3M`) | **218,780** sales |
| **2026 Dublin Median Sale Price** | **€475,721** |
| Highest 2025+ Area Median | **`A94` Blackrock / Monkstown / Stillorgan (€815,388, 0.7 km to transit)** |
| **Raw Transit Proximity Gap (Second-Hand, 2024+)** | **`+€85,000`** (`€495k` `<1.5 km` vs `€410k` `>4.0 km` to Luas/DART) |
| **Within-Postcode Fixed-Effects Estimate (2024+, n=28,921)** | **`-1.28%/km`** (`-€9,455/km`, **`+€23,637`** per 2.5 km closer, `t = -3.59`, `p = 3.3e-4`) |
| TFI GTFS Stops Joined | **128** Luas stops + **58** Greater Dublin Rail/DART stops |
| Dublin 2025 Avg Rent (`RIA02`) | **€2,158.80/mo** *(used for postcode gross yield context)* |

---

## 1. HPM09-Detrended Target Modeling (Temporal Holdout: Train `<2025`, Test `2025–2026`, `n=32,973`)

Tree ensembles trained on raw nominal prices cannot extrapolate post-2024 Dublin house-price inflation, producing severe negative bias (`-€27k` to `-€31k`) on 2025–2026 sales. Detrending the target with CSO's Dublin Property Price Index — `log(sale_price_eur / HPM09_index_at_sale_date)` — and re-inflating predictions at evaluation time eliminates the macro inflation lag and lifts XGBoost above Ridge Regression on strict out-of-time evaluation:

| Model | Raw Holdout MAE | Raw R² (log) | Raw Median Bias | **Detrended Holdout MAE** | **Detrended R² (log)** | **Detrended Median Bias** |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost** | €188,184 | 0.2357 | €-26,878 | **€186,904** | **0.2615** | **€+9,185** |
| **Random Forest** | €190,539 | 0.2183 | €-30,533 | **€189,197** | **0.2480** | **€+7,354** |
| **Ridge Regression** | €188,739 | 0.2551 | €+1,472 | **€188,496** | **0.2553** | €-6,022 |

---

## 2. Raw Transit Gap vs Within-Postcode Fixed-Effects Hedonic Regression

The raw `+€85,000` gap between second-hand Dublin homes `<1.5 km` vs `>4.0 km` from rail/Luas conflates transit proximity with neighbourhood wealth (affluent southside coastal postcodes such as Blackrock `A94`, Dún Laoghaire `A96`, and Ballsbridge `D04` sit directly on the DART and Luas Green Line).

To isolate the true within-postcode transit effect, we match addresses to **87 sub-postcode Dublin localities across 21 multi-locality postcodes** and estimate an OLS fixed-effects hedonic regression (`price ~ dist_to_transit + C(postcode) + C(year) + is_new_build`):

| Specification | Sample | Transit Proximity Effect | Implied 2.5 km Closer | Statistical Significance |
|---|---|---:|---:|---|
| **Raw Uncontrolled Gap** (`<1.5 km` vs `>4.0 km`) | 2024+ 2nd-hand | — | **`+€85,000`** | Confounded by postcode wealth |
| **Within-Postcode FE (2024+)** | `n = 28,921` (21 postcodes, 87 suburbs) | **`-1.28%/km`** (`-€9,455/km`) | **`+€23,637`** | `t = -3.59`, `p = 3.29e-4`, `R² = 0.255` |
| **Within-Postcode FE (2010–2026)** | `n = 145,178` (21 postcodes, 87 suburbs) | **`-1.14%/km`** | — | `t = -6.98`, `p < 1e-11`, `R² = 0.386` |

> Controlling for postcode fixed effects reduces the headline `+€85,000` gap to **`+€23,637`** (~72% of the raw gap is neighbourhood wealth sorting; ~28% is a statistically significant within-postcode transit proximity premium).

---

## 3. Residual Diagnosis & Omitted PPR Attributes

Even after removing macro inflation via `HPM09`, **~73.8%** of log-price variance on 2025–2026 sales remains unexplained (`MAE €186,904`, `P50 |err| €104k`). Both [`app/streamlit_app.py`](app/streamlit_app.py) (**Residual Diagnosis** tab) and [`dashboard/index.html`](dashboard/index.html) surface predicted-vs-actual diagnostics, SHAP drivers, and explicit attribution of the four physical attributes omitted from Ireland's public Property Price Register:

1. **Internal Floor Area (sq.m.):** A 55 sq.m. 1-bed apartment and a 180 sq.m. 4-bed period house in `D04` share identical postcode and transit coordinates.
2. **BER Energy Rating (A1–G):** Green-energy premiums for A/B-rated homes vs E–G stock are unrecorded in PSRA PPR.
3. **Condition & Renovations:** Probate/derelict sales vs architect-renovated turnkey properties create wide within-street residuals.
4. **Property Sub-Type & Bedrooms:** PPR records only New vs Second-Hand Dwelling, pooling apartments, terraces, and detached homes together.

---

## Charts & Interactive Tools

| Annual Price & Volume | Postcode Median Prices & Transit |
|---|---|
| ![Dublin Price Trend](reports/figures/01_dublin_price_trend_and_volume.png) | ![Dublin Postcode Prices](reports/figures/02_dublin_postcode_prices_and_transit.png) |

| Transit Proximity Gap (Uncontrolled) | Raw vs HPM09-Detrended Holdout R² & SHAP |
|---|---|
| ![Transit Proximity Premium](reports/figures/03_transit_proximity_premium.png) | ![Model Comparison & SHAP](reports/figures/04_model_comparison_and_shap.png) |

- **Interactive HTML Dashboard:** [dashboard/index.html](dashboard/index.html) *(includes Raw vs Detrended comparison, Fixed-Effects check, and Residual Diagnosis scatter panel)*
- **Streamlit Interactive App:** `streamlit run app/streamlit_app.py` *(Valuation + live SHAP tab & Residual Diagnosis tab)*
- **FastAPI Service + Docker:** `app/api.py` (`/health`, `/predict` with HPM09 re-inflation) & `Dockerfile`
- **SQL Star Schema:** [sql/01_schema_postgresql.sql](sql/01_schema_postgresql.sql) · [sql/02_analytics_queries.sql](sql/02_analytics_queries.sql)
- **Data Sources & SHA-256:** [DATA_SOURCE.md](DATA_SOURCE.md)
- **Data Quality & Model Report:** [reports/dq_and_model_report.md](reports/dq_and_model_report.md)

---

## How to Reproduce

Place `PPR-ALL.csv`, `RIA02.csv`, `HPM09.csv`, and extracted `gtfs_luas/` and `gtfs_rail/` directories under `data/raw/` (see [DATA_SOURCE.md](DATA_SOURCE.md)), then run:

```bash
pip install -r requirements.txt
python3 scripts/build_pipeline.py
python3 tests/test_project4.py

# Launch interactive Streamlit app or FastAPI service
streamlit run app/streamlit_app.py
uvicorn app.api:app --reload
```
