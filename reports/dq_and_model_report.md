# Data Quality & Model Evaluation Report

## 1. PPR + GTFS + HPM09 Coverage
- Total Ireland PPR sales ingested: **827,016**
- Dublin sales (`County == 'Dublin'`): **259,102** (`2010-01-01` to `2026-12-18`)
- Matched via Eircode routing key: **87,660** (33.8%)
- Matched via Address regex (`Dublin 1..24`, towns): **143,283** (55.3%)
- Unmatched (generic/rural addresses): **28,159** (10.9%)
- Full-market-price ML-ready rows (`€50k–€3M`, matched): **218,780**

## 2. Raw vs HPM09-Detrended Temporal Holdout (Train `<2025`, Test `2025–2026`, n=32,973)

Target comparison: **Raw** `log1p(sale_price_eur)` vs **HPM09-Detrended** `log(sale_price_eur / HPM09_index_at_sale_date)` re-inflated at evaluation time.

| Model | Raw Holdout MAE | Raw R² (log) | Raw Median Bias | Detrended Holdout MAE | Detrended R² (log) | Detrended Median Bias |
|---|---:|---:|---:|---:|---:|---:|
| Ridge Regression | €188,739 | 0.2551 | €+1,472 | €188,496 | 0.2553 | €-6,022 |
| Random Forest | €190,539 | 0.2183 | €-30,533 | €189,197 | 0.2480 | €+7,354 |
| XGBoost | €188,184 | 0.2357 | €-26,878 | €186,904 | 0.2615 | €+9,185 |

## 3. Within-Postcode Fixed-Effects Hedonic Regression

Specification: `log(sale_price_eur) ~ nearest_transit_km + C(postcode) + C(sale_year) + is_new_build` on locality-matched Dublin sales across **21** multi-locality postcodes (**87** suburbs).

- **Raw uncontrolled gap (`<1.5 km` vs `>4.0 km`, 2024+ second-hand):** **`+€85,000`**
- **Controlled within-postcode FE (2024+, n=28,921):** `dist_to_transit` = `-0.0129` (`-1.28%` per km, `t = -3.59`, `p = 0.0003291`, `R² = 0.2548`), or `€-9,455/km` in level OLS (implied 2.5 km closer = **`€+23,637`**).
- **Controlled within-postcode FE (All years 2010–2026, n=145,178):** `dist_to_transit` = `-0.0115` (`-1.14%` per km, `t = -6.98`, `R² = 0.3858`).

## 4. Residual Diagnosis & Omitted PPR Attributes
Ireland's public Property Price Register omits **internal floor area (sq.m.)**, **bedroom count**, **BER energy rating**, and **property condition**. Even after removing macro inflation with HPM09, ~73.8% of log-price variance remains within-postcode physical heterogeneity.
