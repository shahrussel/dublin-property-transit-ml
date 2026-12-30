-- ============================================================================
-- 01_schema_postgresql.sql
-- Dublin Property Value & Transit Premium Engine — Star Schema (PostgreSQL 14+)
-- Sources: PSRA Property Price Register (Dublin), TFI GTFS (Luas + Irish Rail),
--          CSO/RTB RIA02 Annual Average Monthly Rent
-- ============================================================================

CREATE SCHEMA IF NOT EXISTS ppr_dw;

CREATE TABLE IF NOT EXISTS ppr_dw.dim_date (
    date_key      INTEGER PRIMARY KEY,         -- YYYYMMDD
    full_date     DATE NOT NULL UNIQUE,
    year          SMALLINT NOT NULL,
    quarter       SMALLINT NOT NULL,
    month         SMALLINT NOT NULL,
    year_month    CHAR(7) NOT NULL
);

CREATE TABLE IF NOT EXISTS ppr_dw.dim_area (
    area_key                  INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    area_code                 VARCHAR(16) NOT NULL UNIQUE, -- D01..D24, D6W, town codes
    area_name                 VARCHAR(60) NOT NULL,
    lat                       NUMERIC(9,6) NOT NULL,
    lon                       NUMERIC(9,6) NOT NULL,
    dist_city_centre_km       NUMERIC(6,2) NOT NULL,
    nearest_luas_km           NUMERIC(6,2) NOT NULL,
    nearest_rail_km           NUMERIC(6,2) NOT NULL,
    nearest_transit_km        NUMERIC(6,2) NOT NULL,
    transit_stops_2_5km       INTEGER NOT NULL,
    daily_transit_trips_2_5km INTEGER NOT NULL,
    avg_monthly_rent_2025_eur NUMERIC(10,2)
);

CREATE TABLE IF NOT EXISTS ppr_dw.dim_property_type (
    property_type_key INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    description_raw   VARCHAR(100) NOT NULL UNIQUE,
    is_new_build      BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS ppr_dw.fact_sales (
    sale_key              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    date_key              INTEGER NOT NULL REFERENCES ppr_dw.dim_date(date_key),
    area_key              INTEGER REFERENCES ppr_dw.dim_area(area_key),
    property_type_key     INTEGER NOT NULL REFERENCES ppr_dw.dim_property_type(property_type_key),
    sale_price_eur        NUMERIC(14,2) NOT NULL,
    not_full_market_price BOOLEAN NOT NULL,
    vat_exclusive         BOOLEAN NOT NULL,
    has_eircode           BOOLEAN NOT NULL,
    match_method          VARCHAR(20) NOT NULL -- eircode, address, unmatched
);

CREATE INDEX IF NOT EXISTS idx_ppr_fact_date ON ppr_dw.fact_sales(date_key);
CREATE INDEX IF NOT EXISTS idx_ppr_fact_area ON ppr_dw.fact_sales(area_key);
