-- ============================================================================
-- 02_analytics_queries.sql
-- Dublin Property Price Register + TFI Transit + CSO Rent Analytics
-- ============================================================================

-- 1. Annual Dublin Full-Market Sales Volume, Mean Price & YoY Growth
WITH yr AS (
    SELECT
        d.year,
        COUNT(*) AS sales_count,
        ROUND(AVG(f.sale_price_eur), 0) AS mean_price_eur
    FROM ppr_dw.fact_sales f
    JOIN ppr_dw.dim_date d ON f.date_key = d.date_key
    WHERE f.not_full_market_price = FALSE
      AND f.sale_price_eur BETWEEN 50000 AND 3000000
    GROUP BY d.year
)
SELECT
    year,
    sales_count,
    mean_price_eur,
    ROUND(100.0 * (mean_price_eur - LAG(mean_price_eur) OVER (ORDER BY year))
          / NULLIF(LAG(mean_price_eur) OVER (ORDER BY year), 0), 2) AS yoy_mean_pct
FROM yr
ORDER BY year;

-- 2. Dublin Area Ranking (2025+) with Transit Proximity & Estimated Gross Yield
SELECT
    a.area_code,
    a.area_name,
    a.nearest_luas_km,
    a.nearest_rail_km,
    a.daily_transit_trips_2_5km,
    COUNT(*) AS sales_2025_plus,
    ROUND(AVG(f.sale_price_eur), 0) AS avg_price_eur,
    a.avg_monthly_rent_2025_eur,
    ROUND(100.0 * (a.avg_monthly_rent_2025_eur * 12) / NULLIF(AVG(f.sale_price_eur), 0), 2) AS est_gross_yield_pct
FROM ppr_dw.fact_sales f
JOIN ppr_dw.dim_date d ON f.date_key = d.date_key
JOIN ppr_dw.dim_area a ON f.area_key = a.area_key
WHERE d.year >= 2025
  AND f.not_full_market_price = FALSE
  AND f.sale_price_eur BETWEEN 50000 AND 3000000
GROUP BY a.area_code, a.area_name, a.nearest_luas_km, a.nearest_rail_km,
         a.daily_transit_trips_2_5km, a.avg_monthly_rent_2025_eur
ORDER BY avg_price_eur DESC;

-- 3. Transit Proximity Band Comparison (Luas / Irish Rail / DART)
SELECT
    CASE
        WHEN a.nearest_transit_km < 1.5 THEN '< 1.5 km'
        WHEN a.nearest_transit_km <= 4.0 THEN '1.5 - 4.0 km'
        ELSE '> 4.0 km'
    END AS transit_band,
    p.is_new_build,
    COUNT(*) AS sales_count,
    ROUND(AVG(f.sale_price_eur), 0) AS avg_price_eur
FROM ppr_dw.fact_sales f
JOIN ppr_dw.dim_date d          ON f.date_key = d.date_key
JOIN ppr_dw.dim_area a          ON f.area_key = a.area_key
JOIN ppr_dw.dim_property_type p ON f.property_type_key = p.property_type_key
WHERE d.year >= 2024
  AND f.not_full_market_price = FALSE
  AND f.sale_price_eur BETWEEN 50000 AND 3000000
GROUP BY 1, 2
ORDER BY 1, 2;
