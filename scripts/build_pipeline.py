#!/usr/bin/env python3
"""
build_pipeline.py
Dublin Property Value & Transit Premium Engine (Irish Public Open Data)
Sources:
  - PSRA Property Price Register Ireland (PPR-ALL.csv, cp1252)
  - Transport for Ireland GTFS (Luas + Irish Rail / DART)
  - CSO / RTB RIA02 Annual Average Monthly Rent (Dublin)
  - CSO HPM09 Residential Property Price Index (Dublin, Base 2015=100)
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
MOD_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
REP_DIR = ROOT / "reports"
DASH_DIR = ROOT / "dashboard"

for d in (PROC_DIR, MOD_DIR, FIG_DIR, REP_DIR, DASH_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Real geographic centroids (WGS84 lat, lon) for Dublin postal districts & major Co. Dublin towns
DUBLIN_AREAS = {
    "D01": ("Dublin 1 (North Inner City)", 53.3522, -6.2564),
    "D02": ("Dublin 2 (South Inner City)", 53.3382, -6.2591),
    "D03": ("Dublin 3 (Clontarf / Drumcondra)", 53.3646, -6.2248),
    "D04": ("Dublin 4 (Ballsbridge / Donnybrook)", 53.3296, -6.2292),
    "D05": ("Dublin 5 (Raheny / Coolock)", 53.3849, -6.1856),
    "D06": ("Dublin 6 (Ranelagh / Rathmines)", 53.3210, -6.2650),
    "D6W": ("Dublin 6W (Terenure / Templeogue)", 53.3068, -6.2980),
    "D07": ("Dublin 7 (Smithfield / Stoneybatter)", 53.3563, -6.2869),
    "D08": ("Dublin 8 (Portobello / Kilmainham)", 53.3358, -6.2932),
    "D09": ("Dublin 9 (Glasnevin / Santry)", 53.3842, -6.2598),
    "D10": ("Dublin 10 (Ballyfermot)", 53.3436, -6.3536),
    "D11": ("Dublin 11 (Finglas)", 53.3945, -6.2966),
    "D12": ("Dublin 12 (Crumlin / Walkinstown)", 53.3186, -6.3204),
    "D13": ("Dublin 13 (Howth / Sutton / Baldoyle)", 53.3926, -6.1260),
    "D14": ("Dublin 14 (Dundrum / Rathfarnham)", 53.2935, -6.2547),
    "D15": ("Dublin 15 (Blanchardstown / Castleknock)", 53.3886, -6.3755),
    "D16": ("Dublin 16 (Ballinteer / Knocklyon)", 53.2793, -6.2886),
    "D17": ("Dublin 17 (Coolock / Darndale)", 53.3970, -6.1973),
    "D18": ("Dublin 18 (Sandyford / Leopardstown / Cabinteely)", 53.2665, -6.1986),
    "D20": ("Dublin 20 (Chapelizod / Palmerstown)", 53.3484, -6.3596),
    "D22": ("Dublin 22 (Clondalkin)", 53.3210, -6.3955),
    "D24": ("Dublin 24 (Tallaght / Firhouse)", 53.2859, -6.3647),
    "A94": ("Blackrock / Monkstown / Stillorgan", 53.2967, -6.1782),
    "A96": ("Dún Laoghaire / Dalkey / Killiney", 53.2792, -6.1288),
    "K32": ("Balbriggan / Balrothery", 53.6108, -6.1835),
    "K34": ("Skerries", 53.5818, -6.1103),
    "K36": ("Malahide / Portmarnock", 53.4494, -6.1539),
    "K45": ("Lusk", 53.5262, -6.1669),
    "K56": ("Rush", 53.5226, -6.0913),
    "K67": ("Swords / Donabate", 53.4597, -6.2181),
    "K78": ("Lucan", 53.3568, -6.4494),
}

# Sub-postcode Dublin locality centroids (WGS84) for within-postcode transit distance variation
DUBLIN_LOCALITIES = [
    ("D03", "Clontarf", r"\bclontarf\b", 53.3636, -6.2055),
    ("D03", "Drumcondra", r"\bdrumcondra\b", 53.3694, -6.2564),
    ("D03", "Marino", r"\bmarino\b", 53.3688, -6.2295),
    ("D03", "Fairview", r"\bfairview\b", 53.3633, -6.2356),
    ("D03", "East Wall", r"\beast\s*wall\b", 53.3552, -6.2314),
    ("D04", "Ballsbridge", r"\bballsbridge\b", 53.3292, -6.2300),
    ("D04", "Sandymount", r"\bsandymount\b", 53.3282, -6.2130),
    ("D04", "Donnybrook", r"\bdonnybrook\b", 53.3189, -6.2345),
    ("D04", "Ringsend", r"\bringsend\b", 53.3419, -6.2265),
    ("D04", "Irishtown", r"\birishtown\b", 53.3388, -6.2194),
    ("D05", "Raheny", r"\braheny\b", 53.3806, -6.1753),
    ("D05", "Artane", r"\bartane\b", 53.3822, -6.2116),
    ("D05", "Kilbarrack", r"\bkilbarrack\b", 53.3875, -6.1560),
    ("D05", "Killester", r"\bkillester\b", 53.3736, -6.2036),
    ("D06", "Ranelagh", r"\branelagh\b", 53.3257, -6.2554),
    ("D06", "Rathmines", r"\brathmines\b", 53.3228, -6.2655),
    ("D06", "Rathgar", r"\brathgar\b", 53.3125, -6.2740),
    ("D06", "Milltown", r"\bmilltown\b", 53.3150, -6.2450),
    ("D6W", "Terenure", r"\bterenure\b", 53.3095, -6.2856),
    ("D6W", "Templeogue", r"\btempleogue\b", 53.2966, -6.3065),
    ("D6W", "Harold's Cross", r"\bharold'?s\s*cross\b", 53.3248, -6.2775),
    ("D07", "Smithfield", r"\bsmithfield\b", 53.3489, -6.2784),
    ("D07", "Stoneybatter", r"\bstoneybatter\b", 53.3536, -6.2836),
    ("D07", "Cabra", r"\bcabra\b", 53.3642, -6.2998),
    ("D07", "Phibsborough", r"\bphibsbor(?:ough|o)\b", 53.3607, -6.2725),
    ("D08", "Portobello", r"\bportobello\b", 53.3324, -6.2665),
    ("D08", "Kilmainham", r"\bkilmainham\b", 53.3418, -6.3088),
    ("D08", "Inchicore", r"\binchicore\b", 53.3396, -6.3222),
    ("D08", "Rialto", r"\brialto\b", 53.3372, -6.2968),
    ("D08", "Islandbridge", r"\bislandbridge\b", 53.3468, -6.3060),
    ("D09", "Glasnevin", r"\bglasnevin\b", 53.3740, -6.2755),
    ("D09", "Santry", r"\bsantry\b", 53.3978, -6.2454),
    ("D09", "Beaumont", r"\bbeaumont\b", 53.3910, -6.2248),
    ("D09", "Whitehall", r"\bwhitehall\b", 53.3820, -6.2442),
    ("D12", "Crumlin", r"\bcrumlin\b", 53.3210, -6.3140),
    ("D12", "Walkinstown", r"\bwalkinstown\b", 53.3145, -6.3358),
    ("D12", "Drimnagh", r"\bdrimnagh\b", 53.3304, -6.3188),
    ("D12", "Kimmage", r"\bkimmage\b", 53.3168, -6.2948),
    ("D13", "Howth", r"\bhowth\b", 53.3883, -6.0666),
    ("D13", "Sutton", r"\bsutton\b", 53.3894, -6.1095),
    ("D13", "Baldoyle", r"\bbaldoyle\b", 53.3975, -6.1260),
    ("D13", "Donaghmede", r"\bdonaghmede\b", 53.3964, -6.1610),
    ("D13", "Clongriffin", r"\bclongriffin\b", 53.4048, -6.1502),
    ("D14", "Dundrum", r"\bdundrum\b", 53.2908, -6.2448),
    ("D14", "Rathfarnham", r"\brathfarnham\b", 53.2950, -6.2865),
    ("D14", "Churchtown", r"\bchurchtown\b", 53.2980, -6.2610),
    ("D14", "Clonskeagh", r"\bclonskeagh\b", 53.3095, -6.2375),
    ("D15", "Castleknock", r"\bcastleknock\b", 53.3742, -6.3645),
    ("D15", "Blanchardstown", r"\bblanchardstown\b", 53.3881, -6.3755),
    ("D15", "Clonsilla", r"\bclonsilla\b", 53.3834, -6.4165),
    ("D15", "Ongar", r"\bongar\b", 53.3958, -6.4375),
    ("D15", "Ashtown", r"\bashtown\b", 53.3756, -6.3315),
    ("D15", "Mulhuddart", r"\bmulhuddart\b", 53.4070, -6.3950),
    ("D16", "Ballinteer", r"\bballinteer\b", 53.2756, -6.2545),
    ("D16", "Knocklyon", r"\bknocklyon\b", 53.2810, -6.3195),
    ("D16", "Ballyboden", r"\bballyboden\b", 53.2825, -6.2905),
    ("D18", "Sandyford", r"\bsandyford\b", 53.2740, -6.2155),
    ("D18", "Leopardstown", r"\bleopardstown\b", 53.2665, -6.1975),
    ("D18", "Cabinteely", r"\bcabinteely\b", 53.2610, -6.1540),
    ("D18", "Stepaside", r"\bstepaside\b", 53.2528, -6.2125),
    ("D18", "Carrickmines", r"\bcarrickmines\b", 53.2545, -6.1785),
    ("D18", "Foxrock", r"\bfoxrock\b", 53.2682, -6.1735),
    ("D18", "Cherrywood", r"\bcherrywood\b", 53.2458, -6.1455),
    ("D20", "Chapelizod", r"\bchapelizod\b", 53.3478, -6.3442),
    ("D20", "Palmerstown", r"\bpalmerstown\b", 53.3532, -6.3755),
    ("D24", "Tallaght", r"\btallaght\b", 53.2877, -6.3735),
    ("D24", "Firhouse", r"\bfirhouse\b", 53.2815, -6.3375),
    ("D24", "Citywest", r"\bcitywest\b", 53.2868, -6.4255),
    ("D24", "Saggart", r"\bsaggart\b", 53.2804, -6.4435),
    ("A94", "Blackrock", r"\bblackrock\b", 53.3015, -6.1778),
    ("A94", "Monkstown", r"\bmonkstown\b", 53.2932, -6.1542),
    ("A94", "Stillorgan", r"\bstillorgan\b", 53.2886, -6.1975),
    ("A94", "Booterstown", r"\bbooterstown\b", 53.3095, -6.1950),
    ("A94", "Mount Merrion", r"\bmount\s*merrion\b", 53.2980, -6.2085),
    ("A96", "Dún Laoghaire", r"\bd[uú]n\s*laoghaire\b", 53.2939, -6.1359),
    ("A96", "Dalkey", r"\bdalkey\b", 53.2775, -6.1035),
    ("A96", "Killiney", r"\bkilliney\b", 53.2615, -6.1135),
    ("A96", "Shankill", r"\bshankill\b", 53.2364, -6.1205),
    ("A96", "Glasthule", r"\bglasthule\b", 53.2880, -6.1245),
    ("A96", "Sallynoggin", r"\bsallynoggin\b", 53.2782, -6.1415),
    ("A96", "Deansgrange", r"\bdeansgrange\b", 53.2788, -6.1635),
    ("K36", "Malahide", r"\bmalahide\b", 53.4508, -6.1544),
    ("K36", "Portmarnock", r"\bportmarnock\b", 53.4235, -6.1375),
    ("K67", "Swords", r"\bswords\b", 53.4597, -6.2181),
    ("K67", "Donabate", r"\bdonabate\b", 53.4852, -6.1510),
    ("K78", "Lucan", r"\blucan\b", 53.3568, -6.4494),
    ("K78", "Adamstown", r"\badamstown\b", 53.3365, -6.4620),
]
COMPILED_LOCALITIES = [(code, loc, re.compile(pat, re.I), lat, lon) for code, loc, pat, lat, lon in DUBLIN_LOCALITIES]

EIRCODE_TO_AREA = {k: k for k in DUBLIN_AREAS}

TOWN_PATTERNS = [
    ("D6W", r"\b(?:dublin\s*6w|d6w|terenure|templeogue)\b"),
    ("D01", r"\bdublin\s*1\b"),
    ("D02", r"\bdublin\s*2\b"),
    ("D03", r"\b(?:dublin\s*3|clontarf|drumcondra|marino)\b"),
    ("D04", r"\b(?:dublin\s*4|ballsbridge|donnybrook|sandymount|ringsend)\b"),
    ("D05", r"\b(?:dublin\s*5|raheny|artane)\b"),
    ("D06", r"\b(?:dublin\s*6|ranelagh|rathmines|rathgar)\b"),
    ("D07", r"\b(?:dublin\s*7|smithfield|stoneybatter|cabra|phibsborough)\b"),
    ("D08", r"\b(?:dublin\s*8|portobello|kilmainham|inchicore|rialto)\b"),
    ("D09", r"\b(?:dublin\s*9|glasnevin|santry|beaumont|whitehall)\b"),
    ("D10", r"\b(?:dublin\s*10|ballyfermot)\b"),
    ("D11", r"\b(?:dublin\s*11|finglas)\b"),
    ("D12", r"\b(?:dublin\s*12|crumlin|walkinstown|drimnagh|kimmage)\b"),
    ("D13", r"\b(?:dublin\s*13|howth|sutton|baldoyle|donaghmede)\b"),
    ("D14", r"\b(?:dublin\s*14|dundrum|rathfarnham|churchtown|clonskeagh)\b"),
    ("D15", r"\b(?:dublin\s*15|blanchardstown|castleknock|clonsilla|ongar|mulhuddart)\b"),
    ("D16", r"\b(?:dublin\s*16|ballinteer|knocklyon|ballyboden)\b"),
    ("D17", r"\b(?:dublin\s*17|darndale|priorswood)\b"),
    ("D18", r"\b(?:dublin\s*18|sandyford|leopardstown|cabinteely|stepaside|carrickmines|foxrock)\b"),
    ("D20", r"\b(?:dublin\s*20|chapelizod|palmerstown)\b"),
    ("D22", r"\b(?:dublin\s*22|clondalkin|ballymount)\b"),
    ("D24", r"\b(?:dublin\s*24|tallaght|firhouse|citywest|saggart)\b"),
    ("A94", r"\b(?:blackrock|monkstown|stillorgan|booterstown|mount merrion)\b"),
    ("A96", r"\b(?:dun laoghaire|dún laoghaire|dalkey|killiney|shankill|glasthule|sallynoggin|deansgrange)\b"),
    ("K32", r"\bbalbriggan\b"),
    ("K34", r"\bskerries\b"),
    ("K36", r"\b(?:malahide|portmarnock)\b"),
    ("K45", r"\blusk\b"),
    ("K56", r"\brush\b"),
    ("K67", r"\b(?:swords|donabate|kinsaley)\b"),
    ("K78", r"\b(?:lucan|adamstown|newcastle)\b"),
]
COMPILED_TOWN_PATTERNS = [(code, re.compile(pat, re.I)) for code, pat in TOWN_PATTERNS]

OCONNELL_BRIDGE = (53.3473, -6.2591)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_area(eircode_val: str, address_val: str) -> tuple[str | None, str]:
    ec = str(eircode_val or "").strip().upper().replace(" ", "")
    if len(ec) >= 3:
        rk = ec[:3]
        if rk in EIRCODE_TO_AREA:
            return EIRCODE_TO_AREA[rk], "eircode"
    addr = str(address_val or "")
    for code, pat in COMPILED_TOWN_PATTERNS:
        if pat.search(addr):
            return code, "address"
    return None, "unmatched"


def match_locality(address_val: str) -> tuple[str | None, str | None]:
    addr = str(address_val or "")
    for code, loc, pat, _, _ in COMPILED_LOCALITIES:
        if pat.search(addr):
            return code, loc
    return None, None


def load_gtfs_stops_and_freq(gtfs_dir: Path, mode_label: str) -> pd.DataFrame:
    stops = pd.read_csv(gtfs_dir / "stops.txt", usecols=["stop_id", "stop_name", "stop_lat", "stop_lon"])
    st = pd.read_csv(gtfs_dir / "stop_times.txt", usecols=["stop_id", "trip_id"])
    trips = pd.read_csv(gtfs_dir / "trips.txt", usecols=["trip_id", "service_id"])
    cal = pd.read_csv(gtfs_dir / "calendar.txt")
    if "tuesday" in cal.columns:
        wk_services = set(cal[cal["tuesday"] == 1]["service_id"].astype(str))
        trips_wk = trips[trips["service_id"].astype(str).isin(wk_services)]
        if len(trips_wk) > 0:
            st = st[st["trip_id"].isin(set(trips_wk["trip_id"]))]
    freq = st.groupby("stop_id").size().reset_index(name="daily_trips")
    stops = stops.merge(freq, on="stop_id", how="left")
    stops["daily_trips"] = stops["daily_trips"].fillna(0).astype(int)
    stops["mode"] = mode_label
    return stops


def load_hpm09_dublin(hpm_path: Path) -> dict[str, float]:
    hpm = pd.read_csv(hpm_path, low_memory=False)
    sub = hpm[
        (hpm["Statistic Label"] == "Residential Property Price Index")
        & (hpm["Type of Residential Property"] == "Dublin - all residential properties")
    ].copy()
    sub["VALUE"] = pd.to_numeric(sub["VALUE"], errors="coerce")
    sub = sub.dropna(subset=["VALUE"])
    sub["year_month"] = sub["TLIST(M1)"].astype(str).map(lambda s: f"{s[:4]}-{s[4:6]}")
    sub = sub.sort_values("year_month")
    return {r.year_month: float(r.VALUE) for r in sub.itertuples()}


def fit_within_postcode_fe_ols(df: pd.DataFrame, target_col: str) -> dict:
    """
    Exact OLS fixed-effects hedonic regression:
        target ~ locality_nearest_transit_km + is_new_build + C(area_code) + C(sale_year)
    Uses QR decomposition via numpy.linalg.lstsq + exact classical OLS standard errors.
    """
    y = df[target_col].to_numpy(dtype=np.float64)
    n = len(y)
    # Build design matrix: intercept, dist_to_transit, is_new_build, postcode dummies, year dummies
    area_dummies = pd.get_dummies(df["area_code"], prefix="area", drop_first=True, dtype=float)
    year_dummies = pd.get_dummies(df["sale_year"], prefix="yr", drop_first=True, dtype=float)
    X_df = pd.concat(
        [
            pd.Series(1.0, index=df.index, name="intercept"),
            df[["locality_nearest_transit_km", "is_new_build"]].astype(float),
            area_dummies,
            year_dummies,
        ],
        axis=1,
    )
    X = X_df.to_numpy(dtype=np.float64)
    k = X.shape[1]
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    rss = float(np.sum(resid ** 2))
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - rss / tss
    dof = n - k
    sigma2 = rss / dof
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    t_vals = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=dof)

    idx_dist = 1
    idx_new = 2
    return {
        "n_obs": int(n),
        "n_postcodes": int(df["area_code"].nunique()),
        "n_localities": int(df["locality_name"].nunique()),
        "r2": round(float(r2), 4),
        "dist_coef": round(float(beta[idx_dist]), 6),
        "dist_se": round(float(se[idx_dist]), 6),
        "dist_t": round(float(t_vals[idx_dist]), 2),
        "dist_p": float(f"{p_vals[idx_dist]:.3e}"),
        "is_new_coef": round(float(beta[idx_new]), 6),
        "is_new_se": round(float(se[idx_new]), 6),
        "is_new_t": round(float(t_vals[idx_new]), 2),
    }


def main():
    ppr_path = RAW_DIR / "PPR-ALL.csv"
    ria_path = RAW_DIR / "RIA02.csv"
    hpm_path = RAW_DIR / "HPM09.csv"
    assert ppr_path.exists(), f"Missing {ppr_path}"
    assert hpm_path.exists(), f"Missing {hpm_path}"

    raw_files = [
        "PPR-ALL.csv", "RIA02.csv", "HPM09.csv", "GTFS_LUAS.zip", "GTFS_Irish_Rail.zip",
    ]
    hashes = {f: (round((RAW_DIR / f).stat().st_size / (1024 * 1024), 2), sha256_file(RAW_DIR / f)) for f in raw_files}

    # 1. Load GTFS real transit data (Luas + Irish Rail / DART)
    luas_df = load_gtfs_stops_and_freq(RAW_DIR / "gtfs_luas", "luas")
    rail_df = load_gtfs_stops_and_freq(RAW_DIR / "gtfs_rail", "rail")
    rail_dub = rail_df[(rail_df["stop_lat"].between(53.15, 53.70)) & (rail_df["stop_lon"].between(-6.60, -6.00))].copy()
    print(f"Loaded GTFS: {len(luas_df)} Luas stops, {len(rail_dub)} Greater Dublin Rail/DART stops")

    # 2. Load CSO/RTB RIA02 Dublin 2025 avg rent & CSO HPM09 Dublin Property Price Index
    ria = pd.read_csv(ria_path, low_memory=False)
    ria["VALUE"] = pd.to_numeric(ria["VALUE"], errors="coerce")
    dub_rent_2025 = float(
        ria[(ria["Location"] == "Dublin") & (ria["Number of Bedrooms"] == "All bedrooms")
            & (ria["Property Type"] == "All property types") & (ria["Year"] == 2025)]["VALUE"].dropna().iloc[0]
    )
    hpm09_by_ym = load_hpm09_dublin(hpm_path)
    latest_hpm_ym = max(hpm09_by_ym.keys())
    latest_hpm_val = hpm09_by_ym[latest_hpm_ym]
    # Forward-fill Nov/Dec 2026 from latest published HPM09 (Oct 2026)
    for extra_ym in ("2026-11", "2026-12", "2027-01"):
        hpm09_by_ym.setdefault(extra_ym, latest_hpm_val)

    # 3. Build dim_area with real GTFS distances + locality transit distance lookup
    area_rows = []
    for idx, (code, (name, lat, lon)) in enumerate(sorted(DUBLIN_AREAS.items()), 1):
        l_dists = [haversine_km(lat, lon, float(r.stop_lat), float(r.stop_lon)) for r in luas_df.itertuples()]
        r_dists = [haversine_km(lat, lon, float(r.stop_lat), float(r.stop_lon)) for r in rail_dub.itertuples()]
        nearest_luas = min(l_dists)
        nearest_rail = min(r_dists)
        luas_2_5 = [(d, int(t)) for d, t in zip(l_dists, luas_df["daily_trips"]) if d <= 2.5]
        rail_2_5 = [(d, int(t)) for d, t in zip(r_dists, rail_dub["daily_trips"]) if d <= 2.5]
        area_rows.append({
            "area_key": idx,
            "area_code": code,
            "area_name": name,
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "dist_city_centre_km": round(haversine_km(lat, lon, OCONNELL_BRIDGE[0], OCONNELL_BRIDGE[1]), 2),
            "nearest_luas_km": round(nearest_luas, 2),
            "nearest_rail_km": round(nearest_rail, 2),
            "nearest_transit_km": round(min(nearest_luas, nearest_rail), 2),
            "transit_stops_2_5km": len(luas_2_5) + len(rail_2_5),
            "daily_transit_trips_2_5km": sum(t for _, t in luas_2_5) + sum(t for _, t in rail_2_5),
            "avg_monthly_rent_2025_eur": round(dub_rent_2025, 2),
        })
    dim_area = pd.DataFrame(area_rows)
    dim_area.to_csv(PROC_DIR / "dim_area.csv", index=False)

    # Compute exact GTFS nearest_transit_km for each sub-postcode locality
    locality_dist = {}
    for code, loc, _, llat, llon in DUBLIN_LOCALITIES:
        nd_luas = min(haversine_km(llat, llon, float(r.stop_lat), float(r.stop_lon)) for r in luas_df.itertuples())
        nd_rail = min(haversine_km(llat, llon, float(r.stop_lat), float(r.stop_lon)) for r in rail_dub.itertuples())
        locality_dist[loc] = round(min(nd_luas, nd_rail), 3)

    # 4. Load PPR-ALL.csv (cp1252) and filter strictly to Dublin
    ppr = pd.read_csv(ppr_path, encoding="cp1252", low_memory=False)
    total_ie_rows = len(ppr)
    dub = ppr[ppr["County"].astype(str).str.strip().str.lower() == "dublin"].copy()
    dub["sale_date"] = pd.to_datetime(dub["Date of Sale (dd/mm/yyyy)"], format="%d/%m/%Y", errors="coerce")
    dub = dub.dropna(subset=["sale_date"]).copy()
    dub["sale_price_eur"] = (
        dub["Price (€)"].astype(str).str.replace("€", "", regex=False).str.replace(",", "", regex=False).str.strip()
    )
    dub["sale_price_eur"] = pd.to_numeric(dub["sale_price_eur"], errors="coerce")
    dub = dub.dropna(subset=["sale_price_eur"]).copy()

    dub["not_full_market_price"] = (dub["Not Full Market Price"].astype(str).str.strip().str.lower() == "yes").astype(int)
    dub["vat_exclusive"] = (dub["VAT Exclusive"].astype(str).str.strip().str.lower() == "yes").astype(int)
    dub["has_eircode"] = (dub["Eircode"].notna() & (dub["Eircode"].astype(str).str.strip() != "")).astype(int)
    dub["description_raw"] = dub["Description of Property"].astype(str).str.strip()
    dub["is_new_build"] = dub["description_raw"].str.lower().str.contains("new").astype(int)
    dub["year_month"] = dub["sale_date"].dt.strftime("%Y-%m")
    dub["hpm09_index"] = dub["year_month"].map(lambda ym: hpm09_by_ym.get(ym, latest_hpm_val))

    parsed = [parse_area(e, a) for e, a in zip(dub["Eircode"], dub["Address"])]
    dub["area_code"] = [x[0] for x in parsed]
    dub["match_method"] = [x[1] for x in parsed]
    eircode_matched = int((dub["match_method"] == "eircode").sum())
    addr_matched = int((dub["match_method"] == "address").sum())
    unmatched = int((dub["match_method"] == "unmatched").sum())

    loc_matches = [match_locality(a) for a in dub["Address"]]
    dub["locality_area"] = [x[0] for x in loc_matches]
    dub["locality_name"] = [x[1] for x in loc_matches]

    # Build dim_date & dim_property_type
    min_d, max_d = dub["sale_date"].min(), dub["sale_date"].max()
    d_idx = pd.date_range(min_d, max_d, freq="D")
    dim_date = pd.DataFrame({
        "date_key": d_idx.strftime("%Y%m%d").astype(int),
        "full_date": d_idx.strftime("%Y-%m-%d"),
        "year": d_idx.year,
        "quarter": d_idx.quarter,
        "month": d_idx.month,
        "year_month": d_idx.strftime("%Y-%m"),
        "hpm09_dublin_index": [hpm09_by_ym.get(ym, latest_hpm_val) for ym in d_idx.strftime("%Y-%m")],
    })

    dim_ptype = (
        dub[["description_raw", "is_new_build"]].drop_duplicates().sort_values("description_raw").reset_index(drop=True)
    )
    dim_ptype.insert(0, "property_type_key", range(1, len(dim_ptype) + 1))

    fact = dub.merge(dim_area[["area_code", "area_key"]], on="area_code", how="left")
    fact = fact.merge(dim_ptype[["description_raw", "property_type_key"]], on="description_raw", how="left")
    fact_sales = pd.DataFrame({
        "date_key": fact["sale_date"].dt.strftime("%Y%m%d").astype(int),
        "area_key": fact["area_key"],
        "property_type_key": fact["property_type_key"].astype(int),
        "sale_price_eur": fact["sale_price_eur"].round(2),
        "not_full_market_price": fact["not_full_market_price"].astype(int),
        "vat_exclusive": fact["vat_exclusive"].astype(int),
        "has_eircode": fact["has_eircode"].astype(int),
        "match_method": fact["match_method"],
    })
    fact_sales.insert(0, "sale_key", range(1, len(fact_sales) + 1))

    sqlite_path = PROC_DIR / "dublin_property_dw.sqlite"
    if sqlite_path.exists():
        sqlite_path.unlink()
    conn = sqlite3.connect(sqlite_path)
    dim_date.to_sql("dim_date", conn, index=False)
    dim_area.to_sql("dim_area", conn, index=False)
    dim_ptype.to_sql("dim_property_type", conn, index=False)
    fact_sales.to_sql("fact_sales", conn, index=False)
    conn.execute("CREATE INDEX idx_fact_date ON fact_sales(date_key)")
    conn.execute("CREATE INDEX idx_fact_area ON fact_sales(area_key)")
    conn.commit()
    conn.close()

    # 5. Modeling Data (full-market price, €50k–€3M, matched to Dublin area)
    ml_df = dub[
        (dub["not_full_market_price"] == 0)
        & (dub["sale_price_eur"].between(50_000, 3_000_000))
        & (dub["area_code"].notna())
    ].copy()
    ml_df["sale_year"] = ml_df["sale_date"].dt.year.astype(int)
    ml_df["sale_month"] = ml_df["sale_date"].dt.month.astype(int)
    ml_df = ml_df.merge(
        dim_area[["area_code", "lat", "lon", "dist_city_centre_km", "nearest_luas_km",
                  "nearest_rail_km", "nearest_transit_km", "transit_stops_2_5km", "daily_transit_trips_2_5km"]],
        on="area_code", how="left"
    )
    ml_df["locality_nearest_transit_km"] = ml_df["locality_name"].map(locality_dist)
    print(f"Dublin total={len(dub):,} | Matched={eircode_matched+addr_matched:,} ({100*(eircode_matched+addr_matched)/len(dub):.1f}%) | ML-ready={len(ml_df):,}")

    # Annual trends
    fm_all = dub[(dub["not_full_market_price"] == 0) & (dub["sale_price_eur"].between(50_000, 3_000_000))].copy()
    fm_all["sale_year"] = fm_all["sale_date"].dt.year.astype(int)
    annual = fm_all.groupby("sale_year", as_index=False).agg(
        sales_count=("sale_price_eur", "count"),
        median_price_eur=("sale_price_eur", "median"),
        mean_price_eur=("sale_price_eur", "mean"),
    ).round(0)
    annual.to_csv(PROC_DIR / "annual_trends.csv", index=False)

    # Area KPIs (2025+ full-market sales)
    area_recent = ml_df[ml_df["sale_year"] >= 2025].groupby("area_code", as_index=False).agg(
        sales_2025_plus=("sale_price_eur", "count"),
        median_price_eur=("sale_price_eur", "median"),
        mean_price_eur=("sale_price_eur", "mean"),
        new_build_share_pct=("is_new_build", lambda s: round(100 * float(s.mean()), 1)),
    )
    area_kpis = dim_area.merge(area_recent, on="area_code", how="left")
    area_kpis["est_gross_yield_pct"] = (100 * (area_kpis["avg_monthly_rent_2025_eur"] * 12) / area_kpis["median_price_eur"]).round(2)
    area_kpis = area_kpis.sort_values("median_price_eur", ascending=False).reset_index(drop=True)
    area_kpis.to_csv(PROC_DIR / "area_kpis.csv", index=False)

    # Raw Transit band comparison (2024+ second-hand)
    tb = ml_df[ml_df["sale_year"] >= 2024].copy()
    tb["transit_band"] = np.where(
        tb["nearest_transit_km"] < 1.5, "< 1.5 km",
        np.where(tb["nearest_transit_km"] <= 4.0, "1.5 - 4.0 km", "> 4.0 km")
    )
    transit_comp = tb.groupby(["transit_band", "is_new_build"], as_index=False).agg(
        sales_count=("sale_price_eur", "count"),
        median_price_eur=("sale_price_eur", "median"),
    )
    prem_near = float(transit_comp[(transit_comp["transit_band"] == "< 1.5 km") & (transit_comp["is_new_build"] == 0)]["median_price_eur"].iloc[0])
    prem_far = float(transit_comp[(transit_comp["transit_band"] == "> 4.0 km") & (transit_comp["is_new_build"] == 0)]["median_price_eur"].iloc[0])
    raw_transit_gap_eur = round(prem_near - prem_far, 0)

    # --- Within-Postcode Fixed-Effects Hedonic Regression ---
    # Use locality-matched sales where locality_area == area_code AND postcode has >=2 distinct localities
    fe_base = ml_df[
        ml_df["locality_nearest_transit_km"].notna()
        & (ml_df["locality_area"] == ml_df["area_code"])
    ].copy()
    multi_loc_areas = fe_base.groupby("area_code")["locality_name"].nunique()
    valid_fe_areas = set(multi_loc_areas[multi_loc_areas >= 2].index)
    fe_df = fe_base[fe_base["area_code"].isin(valid_fe_areas)].copy()
    fe_df["log_price"] = np.log(fe_df["sale_price_eur"])
    fe_recent = fe_df[fe_df["sale_year"] >= 2024].copy()

    fe_log_all = fit_within_postcode_fe_ols(fe_df, "log_price")
    fe_eur_all = fit_within_postcode_fe_ols(fe_df, "sale_price_eur")
    fe_log_2024 = fit_within_postcode_fe_ols(fe_recent, "log_price")
    fe_eur_2024 = fit_within_postcode_fe_ols(fe_recent, "sale_price_eur")

    # Implied controlled gap for a 2.5 km transit difference (comparable to <1.5 km vs >4.0 km raw gap)
    med_2024_price = float(fe_recent["sale_price_eur"].median())
    controlled_pct_per_km_2024 = round(100.0 * (math.exp(fe_log_2024["dist_coef"]) - 1.0), 2)
    controlled_eur_per_km_2024 = round(fe_eur_2024["dist_coef"], 0)
    # Moving 2.5 km closer (-2.5 km) to transit within the same postcode
    controlled_2_5km_gap_eur = round(-2.5 * fe_eur_2024["dist_coef"], 0)
    controlled_2_5km_pct = round(100.0 * (math.exp(-2.5 * fe_log_2024["dist_coef"]) - 1.0), 2)

    fixed_effects_summary = {
        "specification": "log(sale_price_eur) ~ nearest_transit_km + C(postcode) + C(sale_year) + is_new_build",
        "raw_uncontrolled_gap_eur": raw_transit_gap_eur,
        "all_years_2010_2026": {
            "log_model": fe_log_all,
            "eur_model": fe_eur_all,
            "pct_per_km": round(100.0 * (math.exp(fe_log_all["dist_coef"]) - 1.0), 2),
        },
        "recent_2024_plus": {
            "log_model": fe_log_2024,
            "eur_model": fe_eur_2024,
            "median_price_eur": round(med_2024_price, 0),
            "pct_per_km": controlled_pct_per_km_2024,
            "eur_per_km": controlled_eur_per_km_2024,
            "implied_2_5km_closer_eur": controlled_2_5km_gap_eur,
            "implied_2_5km_closer_pct": controlled_2_5km_pct,
        },
    }
    print(
        f"FE HEDONIC (2024+, n={fe_log_2024['n_obs']:,}, {fe_log_2024['n_postcodes']} postcodes, {fe_log_2024['n_localities']} localities): "
        f"dist coef={fe_log_2024['dist_coef']:.4f} ({controlled_pct_per_km_2024:+.2f}%/km, t={fe_log_2024['dist_t']}) | "
        f"EUR coef=€{controlled_eur_per_km_2024:,.0f}/km | Implied 2.5km closer: €{controlled_2_5km_gap_eur:+,.0f} vs raw +€{raw_transit_gap_eur:,.0f}"
    )

    # --- ML Modeling: Raw Target vs HPM09-Detrended Target ---
    num_feats = [
        "sale_year", "sale_month", "is_new_build", "vat_exclusive", "has_eircode",
        "lat", "lon", "dist_city_centre_km", "nearest_luas_km", "nearest_rail_km",
        "transit_stops_2_5km", "daily_transit_trips_2_5km",
    ]
    cat_feats = ["area_code"]
    feat_cols = num_feats + cat_feats

    X = ml_df[feat_cols].copy()
    y_eur = ml_df["sale_price_eur"].values
    hpm_idx = ml_df["hpm09_index"].values
    y_log_raw = np.log1p(y_eur)
    y_log_detrend = np.log(y_eur / hpm_idx)

    def make_pre():
        return ColumnTransformer([
            ("num", StandardScaler(), num_feats),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_feats),
        ])

    def build_model(mname: str):
        if mname == "Ridge Regression":
            return Ridge(alpha=5.0)
        if mname == "Random Forest":
            return RandomForestRegressor(n_estimators=100, max_depth=14, min_samples_leaf=8, n_jobs=-1, random_state=42)
        return XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.06, subsample=0.8,
            colsample_bytree=0.8, random_state=42, n_jobs=-1, verbosity=0,
        )

    mnames = ["Ridge Regression", "Random Forest", "XGBoost"]

    # Deterministic 5-fold CV (50k sample) for Raw & Detrended
    cv_sample = ml_df.sample(n=min(50_000, len(ml_df)), random_state=42)
    X_cv = cv_sample[feat_cols].copy()
    y_cv_eur = cv_sample["sale_price_eur"].values
    hpm_cv = cv_sample["hpm09_index"].values
    y_cv_raw = np.log1p(y_cv_eur)
    y_cv_det = np.log(y_cv_eur / hpm_cv)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_results_raw, cv_results_det = {}, {}
    for mname in mnames:
        for mode_lbl, y_t, out_dict in [("raw", y_cv_raw, cv_results_raw), ("detrended", y_cv_det, cv_results_det)]:
            maes, medaes, r2s, mapes = [], [], [], []
            for tr_i, va_i in kf.split(X_cv):
                pipe = Pipeline([("pre", make_pre()), ("model", build_model(mname))])
                pipe.fit(X_cv.iloc[tr_i], y_t[tr_i])
                raw_pred = pipe.predict(X_cv.iloc[va_i])
                preds = np.expm1(raw_pred) if mode_lbl == "raw" else np.exp(raw_pred) * hpm_cv[va_i]
                true_v = y_cv_eur[va_i]
                maes.append(mean_absolute_error(true_v, preds))
                medaes.append(median_absolute_error(true_v, preds))
                r2s.append(r2_score(np.log1p(true_v), np.log1p(np.maximum(preds, 1.0))))
                mapes.append(float(np.mean(np.abs(true_v - preds) / true_v) * 100))
            out_dict[mname] = {
                "cv_mae_eur": round(float(np.mean(maes)), 0),
                "cv_medae_eur": round(float(np.mean(medaes)), 0),
                "cv_r2_log": round(float(np.mean(r2s)), 4),
                "cv_mape_pct": round(float(np.mean(mapes)), 2),
            }
        print(
            f"CV [{mname}]: RAW MAE €{cv_results_raw[mname]['cv_mae_eur']:,.0f} R2={cv_results_raw[mname]['cv_r2_log']:.4f} | "
            f"HPM09-DETRENDED MAE €{cv_results_det[mname]['cv_mae_eur']:,.0f} R2={cv_results_det[mname]['cv_r2_log']:.4f}"
        )

    # Temporal Holdout (train < 2025, test >= 2025) on ALL matched rows — Raw vs HPM09-Detrended
    tr_mask = (ml_df["sale_year"] < 2025).values
    te_mask = (ml_df["sale_year"] >= 2025).values
    X_tr, X_te = X.iloc[tr_mask], X.iloc[te_mask]
    y_tr_raw, y_tr_det = y_log_raw[tr_mask], y_log_detrend[tr_mask]
    y_te_eur, hpm_te = y_eur[te_mask], hpm_idx[te_mask]

    holdout_raw, holdout_det = {}, {}
    holdout_preds_xgb = {}
    rng = np.random.default_rng(42)
    rf_sub_idx = rng.choice(len(X_tr), size=min(80_000, len(X_tr)), replace=False)

    for mname in mnames:
        for mode_lbl, y_t, out_dict in [("raw", y_tr_raw, holdout_raw), ("detrended", y_tr_det, holdout_det)]:
            pipe = Pipeline([("pre", make_pre()), ("model", build_model(mname))])
            if mname == "Random Forest":
                pipe.fit(X_tr.iloc[rf_sub_idx], y_t[rf_sub_idx])
            else:
                pipe.fit(X_tr, y_t)
            p_raw = pipe.predict(X_te)
            preds = np.expm1(p_raw) if mode_lbl == "raw" else np.exp(p_raw) * hpm_te
            bias_eur = float(np.median(preds - y_te_eur))
            out_dict[mname] = {
                "holdout_mae_eur": round(float(mean_absolute_error(y_te_eur, preds)), 0),
                "holdout_medae_eur": round(float(median_absolute_error(y_te_eur, preds)), 0),
                "holdout_r2_log": round(float(r2_score(np.log1p(y_te_eur), np.log1p(np.maximum(preds, 1.0)))), 4),
                "holdout_mape_pct": round(float(np.mean(np.abs(y_te_eur - preds) / y_te_eur) * 100), 2),
                "holdout_median_bias_eur": round(bias_eur, 0),
            }
            if mname == "XGBoost":
                holdout_preds_xgb[mode_lbl] = preds
        print(
            f"HOLDOUT 2025+ [{mname}]: "
            f"RAW MAE €{holdout_raw[mname]['holdout_mae_eur']:,.0f} R2={holdout_raw[mname]['holdout_r2_log']:.4f} (bias €{holdout_raw[mname]['holdout_median_bias_eur']:+,.0f}) -> "
            f"HPM09-DETRENDED MAE €{holdout_det[mname]['holdout_mae_eur']:,.0f} R2={holdout_det[mname]['holdout_r2_log']:.4f} (bias €{holdout_det[mname]['holdout_median_bias_eur']:+,.0f})"
        )

    best_name = max(holdout_det, key=lambda k: holdout_det[k]["holdout_r2_log"])

    # Fit final production HPM09-detrended XGBoost model on ALL matched rows
    final_pipe = Pipeline([("pre", make_pre()), ("model", build_model("XGBoost"))])
    final_pipe.fit(X, y_log_detrend)
    joblib.dump(final_pipe, MOD_DIR / "dublin_price_model.joblib")

    # Compute SHAP feature importance on 2,000-row sample of detrended XGBoost
    pre = final_pipe.named_steps["pre"]
    mdl = final_pipe.named_steps["model"]
    feat_names = num_feats + list(pre.named_transformers_["cat"].get_feature_names_out(cat_feats))
    shap_sample = X.sample(n=min(2000, len(X)), random_state=42)
    X_shap = pre.transform(shap_sample)
    explainer = shap.TreeExplainer(mdl)
    sv = explainer.shap_values(X_shap)
    mean_abs_shap = np.abs(sv).mean(axis=0)
    shap_df = pd.DataFrame({"feature": feat_names, "mean_abs_shap": mean_abs_shap}).sort_values("mean_abs_shap", ascending=False).head(12)
    shap_top = [{"feature": r.feature, "mean_abs_shap": round(float(r.mean_abs_shap), 4)} for r in shap_df.itertuples()]

    # Build Residual Diagnosis artifact on 2025/2026 Temporal Holdout (Detrended XGBoost)
    te_df = ml_df.iloc[te_mask][["sale_year", "sale_month", "area_code", "is_new_build", "sale_price_eur"]].copy()
    te_df["pred_raw_eur"] = holdout_preds_xgb["raw"]
    te_df["pred_detrended_eur"] = holdout_preds_xgb["detrended"]
    te_df["residual_eur"] = te_df["sale_price_eur"] - te_df["pred_detrended_eur"]
    te_df["abs_err_eur"] = te_df["residual_eur"].abs()
    te_df["pct_err"] = 100.0 * te_df["residual_eur"] / te_df["sale_price_eur"]

    sample_diag = te_df.sample(n=min(360, len(te_df)), random_state=42).copy()
    scatter_points = [
        {
            "area": r.area_code,
            "year": int(r.sale_year),
            "is_new": int(r.is_new_build),
            "actual": round(float(r.sale_price_eur), 0),
            "predicted": round(float(r.pred_detrended_eur), 0),
            "residual": round(float(r.residual_eur), 0),
        }
        for r in sample_diag.itertuples()
    ]
    area_resid = te_df.groupby("area_code", as_index=False).agg(
        sales=("sale_price_eur", "count"),
        median_actual=("sale_price_eur", "median"),
        median_pred=("pred_detrended_eur", "median"),
        mae=("abs_err_eur", "mean"),
        median_residual=("residual_eur", "median"),
    ).sort_values("mae", ascending=False)

    residual_diagnosis = {
        "holdout_period": "2025–2026",
        "n_holdout_sales": int(len(te_df)),
        "raw_xgb_mae_eur": holdout_raw["XGBoost"]["holdout_mae_eur"],
        "detrended_xgb_mae_eur": holdout_det["XGBoost"]["holdout_mae_eur"],
        "raw_xgb_r2_log": holdout_raw["XGBoost"]["holdout_r2_log"],
        "detrended_xgb_r2_log": holdout_det["XGBoost"]["holdout_r2_log"],
        "raw_xgb_median_bias_eur": holdout_raw["XGBoost"]["holdout_median_bias_eur"],
        "detrended_xgb_median_bias_eur": holdout_det["XGBoost"]["holdout_median_bias_eur"],
        "p50_abs_err_eur": round(float(te_df["abs_err_eur"].quantile(0.50)), 0),
        "p90_abs_err_eur": round(float(te_df["abs_err_eur"].quantile(0.90)), 0),
        "unexplained_log_variance_pct": round(100.0 * (1.0 - holdout_det["XGBoost"]["holdout_r2_log"]), 1),
        "omitted_ppr_attributes": [
            {
                "attribute": "Internal Floor Area (sq.m.)",
                "impact": "Primary driver of within-postcode dispersion (e.g. a 55 sq.m. 1-bed apartment vs a 180 sq.m. 4-bed period house in D04 share identical postcode/transit features).",
            },
            {
                "attribute": "BER Energy Rating (A1–G)",
                "impact": "SEAI/CSO studies show A/B-rated Dublin homes command a material green premium over E–G rated stock, unrecorded in PSRA PPR.",
            },
            {
                "attribute": "Property Condition & Turnkey Renovations",
                "impact": "Derelict/probate sales vs architect-renovated turnkey homes create large negative/positive residuals within the same street.",
            },
            {
                "attribute": "Property Sub-Type & Bedroom Count",
                "impact": "PPR distinguishes only New vs Second-Hand Dwelling; apartments, terraces, semi-detached, and detached homes are pooled together.",
            },
        ],
        "highest_dispersion_areas": area_resid.head(8).round(0).to_dict(orient="records"),
        "scatter_sample": scatter_points,
    }
    (MOD_DIR / "residual_diagnosis.json").write_text(json.dumps(residual_diagnosis, indent=2), encoding="utf-8")

    # Area lookup JSON + model_metadata.json
    area_lookup = {}
    for r in area_kpis.itertuples():
        area_lookup[r.area_code] = {
            "area_name": r.area_name,
            "lat": float(r.lat),
            "lon": float(r.lon),
            "dist_city_centre_km": float(r.dist_city_centre_km),
            "nearest_luas_km": float(r.nearest_luas_km),
            "nearest_rail_km": float(r.nearest_rail_km),
            "nearest_transit_km": float(r.nearest_transit_km),
            "transit_stops_2_5km": int(r.transit_stops_2_5km),
            "daily_transit_trips_2_5km": int(r.daily_transit_trips_2_5km),
            "avg_monthly_rent_2025_eur": float(r.avg_monthly_rent_2025_eur),
            "median_price_2025_plus": float(r.median_price_eur) if pd.notna(r.median_price_eur) else None,
            "est_gross_yield_pct": float(r.est_gross_yield_pct) if pd.notna(r.est_gross_yield_pct) else None,
        }
    (MOD_DIR / "area_lookup.json").write_text(json.dumps(area_lookup, indent=2), encoding="utf-8")
    (MOD_DIR / "model_metadata.json").write_text(json.dumps({
        "best_model": best_name,
        "production_model": "XGBoost (HPM09-Detrended)",
        "target_mode": "hpm09_detrended",
        "target_formula": "log(sale_price_eur / hpm09_index_at_sale_date)",
        "latest_hpm09_ym": latest_hpm_ym,
        "latest_hpm09_value": latest_hpm_val,
        "hpm09_by_ym": hpm09_by_ym,
        "feature_cols": feat_cols,
        "num_feats": num_feats,
        "cat_feats": cat_feats,
        "cv_results_raw": cv_results_raw,
        "cv_results_detrended": cv_results_det,
        "holdout_results_raw": holdout_raw,
        "holdout_results_detrended": holdout_det,
        "fixed_effects_hedonic": fixed_effects_summary,
        "shap_top": shap_top,
        "train_rows_total": int(len(X)),
        "holdout_train_rows": int(tr_mask.sum()),
        "holdout_test_rows": int(te_mask.sum()),
    }, indent=2), encoding="utf-8")

    # --- Summary Charts ---
    NAVY, TEAL, AMBER, CORAL, SLATE = "#1e3a5f", "#0f766e", "#d97706", "#dc2626", "#64748b"
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cbd5e1"})

    # Chart 1: Annual Dublin Median Price & Volume
    fig, ax1 = plt.subplots(figsize=(10.6, 4.7), dpi=160)
    ax1.bar(annual["sale_year"], annual["sales_count"] / 1000, color="#cbd5e1", width=0.68, label="Sales Volume (k)")
    ax1.set_ylabel("Full-Market Sales (thousands)", color=SLATE, fontweight="bold")
    ax1.xaxis.set_major_locator(mtick.MaxNLocator(integer=True))
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(annual["sale_year"], annual["median_price_eur"] / 1000, color=NAVY, marker="o", linewidth=2.3, label="Median Sale Price (€k)")
    ax2.yaxis.set_major_formatter(mtick.StrMethodFormatter("€{x:,.0f}k"))
    ax2.set_ylabel("Median Sale Price (€k)", color=NAVY, fontweight="bold")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=8.5, ncol=2)
    ax1.set_title(f"Dublin Full-Market Residential Sales: Volume & Median Price (2010–{int(annual['sale_year'].max())})", color=NAVY, pad=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_dublin_price_trend_and_volume.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Top 10 vs Bottom 6 Dublin Areas
    ak = area_kpis.dropna(subset=["median_price_eur"]).copy()
    ak_show = pd.concat([ak.head(10), ak.tail(6)]).drop_duplicates().sort_values("median_price_eur", ascending=True)
    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=160)
    bar_cols = [TEAL if d < 1.5 else (NAVY if d <= 4.0 else SLATE) for d in ak_show["nearest_transit_km"]]
    labels = [f"{r.area_code} — {r.area_name.split('(')[0].strip()[:26]}" for r in ak_show.itertuples()]
    ax.barh(labels, ak_show["median_price_eur"] / 1000, color=bar_cols, height=0.62)
    for i, r in enumerate(ak_show.itertuples()):
        ax.text(r.median_price_eur / 1000 + 8, i, f"€{r.median_price_eur/1000:,.0f}k ({r.nearest_transit_km:.1f} km)", va="center", fontsize=7.8)
    ax.set_xlim(0, ak_show["median_price_eur"].max() / 1000 * 1.28)
    ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("€{x:,.0f}k"))
    ax.set_title("Dublin Area Median Sale Price (2025+): Teal <1.5km, Navy 1.5–4km, Slate >4km to Luas/Rail", color=NAVY, pad=12, fontsize=10.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_dublin_postcode_prices_and_transit.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 3: Transit Proximity Premium (New vs Second-Hand, 2024+)
    bands = ["< 1.5 km", "1.5 - 4.0 km", "> 4.0 km"]
    p_old = [float(transit_comp[(transit_comp["transit_band"] == b) & (transit_comp["is_new_build"] == 0)]["median_price_eur"].iloc[0]) / 1000 for b in bands]
    p_new = [float(transit_comp[(transit_comp["transit_band"] == b) & (transit_comp["is_new_build"] == 1)]["median_price_eur"].iloc[0]) / 1000 for b in bands]
    fig, ax = plt.subplots(figsize=(9.2, 4.5), dpi=160)
    xb = np.arange(len(bands))
    w = 0.34
    b1 = ax.bar(xb - w / 2, p_old, width=w, color=NAVY, label="Second-Hand")
    b2 = ax.bar(xb + w / 2, p_new, width=w, color=TEAL, label="New Build")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 8, f"€{v:,.0f}k", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(bands, fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(p_new + p_old) * 1.22)
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("€{x:,.0f}k"))
    ax.set_ylabel("Median Sale Price (€k)", fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Dublin Median Price by Distance to Nearest Luas / DART / Rail Stop (2024+, Uncontrolled)", color=NAVY, pad=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_transit_proximity_premium.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 4: Raw vs HPM09-Detrended Holdout R²(log) + SHAP Top 10 Drivers
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.6, 4.8), dpi=160)
    r2_raw = [holdout_raw[m]["holdout_r2_log"] for m in mnames]
    r2_det = [holdout_det[m]["holdout_r2_log"] for m in mnames]
    xm = np.arange(len(mnames))
    axL.bar(xm - 0.18, r2_raw, width=0.35, color=SLATE, label="Raw Target (log price)")
    axL.bar(xm + 0.18, r2_det, width=0.35, color=TEAL, label="HPM09-Detrended Target")
    for i, (r_r, r_d) in enumerate(zip(r2_raw, r2_det)):
        axL.text(i - 0.18, r_r + 0.008, f"{r_r:.3f}", ha="center", fontsize=8.2)
        axL.text(i + 0.18, r_d + 0.008, f"{r_d:.3f}", ha="center", fontsize=8.2, fontweight="bold", color=TEAL)
    axL.set_xticks(xm)
    axL.set_xticklabels([m.replace(" Regression", "") for m in mnames], fontsize=8.8, fontweight="bold")
    axL.set_ylim(0, max(r2_raw + r2_det) * 1.28)
    axL.set_ylabel("Temporal Holdout R² (log EUR)", fontweight="bold")
    axL.set_title("2025–2026 Holdout R²: Raw vs HPM09-Detrended", color=NAVY, fontsize=10.5)
    axL.legend(frameon=False, fontsize=8.2)

    s_rev = shap_df.head(10).iloc[::-1]
    axR.barh(s_rev["feature"], s_rev["mean_abs_shap"], color=NAVY, height=0.62)
    axR.set_title("Top 10 SHAP Drivers (HPM09-Detrended XGBoost)", color=NAVY, fontsize=10.5)
    axR.set_xlabel("mean |SHAP value| (detrended log-price)", fontsize=8.5)
    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "04_model_comparison_and_shap.png", bbox_inches="tight")
    plt.close(fig)

    # Save DATA_SOURCE.md
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    hash_rows = "\n".join(f"| `{k}` | {sz} MB | `{h}` |" for k, (sz, h) in hashes.items())
    (ROOT / "DATA_SOURCE.md").write_text(f"""# Data Sources & Provenance

- **Sources:** Official Irish public open data (no synthetic records).
- **Refreshed At:** {now_utc}
- **Datasets:**
  1. **Property Price Register Ireland (`PPR-ALL.csv`)** — PSRA ([propertypriceregister.ie](https://www.propertypriceregister.ie/)), Open Data (`cp1252`). Filtered to **County Dublin** (`{len(dub):,}` of `{total_ie_rows:,}` total Irish sales, through `{max_d.strftime('%Y-%m-%d')}`).
  2. **Transport for Ireland GTFS** (`GTFS_LUAS.zip`, `GTFS_Irish_Rail.zip`) — National Transport Authority ([transportforireland.ie](https://www.transportforireland.ie/transitData/Data/)).
  3. **CSO / RTB `RIA02.csv`** — Annual Average Monthly Rent (Dublin 2025: **€{dub_rent_2025:,.2f}/mo**).
  4. **CSO `HPM09.csv`** — Dublin Residential Property Price Index (Base 2015=100, through `{latest_hpm_ym}` = `{latest_hpm_val}`), used for HPM09-detrended target modelling.

| File | Size | SHA-256 |
|---|---:|---|
{hash_rows}
""", encoding="utf-8")

    # Save DQ & Model Report
    comp_rows = "\n".join(
        f"| {m} | €{holdout_raw[m]['holdout_mae_eur']:,.0f} | {holdout_raw[m]['holdout_r2_log']:.4f} | €{holdout_raw[m]['holdout_median_bias_eur']:+,.0f} | "
        f"€{holdout_det[m]['holdout_mae_eur']:,.0f} | {holdout_det[m]['holdout_r2_log']:.4f} | €{holdout_det[m]['holdout_median_bias_eur']:+,.0f} |"
        for m in mnames
    )
    (REP_DIR / "dq_and_model_report.md").write_text(f"""# Data Quality & Model Evaluation Report

## 1. PPR + GTFS + HPM09 Coverage
- Total Ireland PPR sales ingested: **{total_ie_rows:,}**
- Dublin sales (`County == 'Dublin'`): **{len(dub):,}** (`{min_d.strftime('%Y-%m-%d')}` to `{max_d.strftime('%Y-%m-%d')}`)
- Matched via Eircode routing key: **{eircode_matched:,}** ({100*eircode_matched/len(dub):.1f}%)
- Matched via Address regex (`Dublin 1..24`, towns): **{addr_matched:,}** ({100*addr_matched/len(dub):.1f}%)
- Unmatched (generic/rural addresses): **{unmatched:,}** ({100*unmatched/len(dub):.1f}%)
- Full-market-price ML-ready rows (`€50k–€3M`, matched): **{len(ml_df):,}**

## 2. Raw vs HPM09-Detrended Temporal Holdout (Train `<2025`, Test `2025–2026`, n={int(te_mask.sum()):,})

Target comparison: **Raw** `log1p(sale_price_eur)` vs **HPM09-Detrended** `log(sale_price_eur / HPM09_index_at_sale_date)` re-inflated at evaluation time.

| Model | Raw Holdout MAE | Raw R² (log) | Raw Median Bias | Detrended Holdout MAE | Detrended R² (log) | Detrended Median Bias |
|---|---:|---:|---:|---:|---:|---:|
{comp_rows}

## 3. Within-Postcode Fixed-Effects Hedonic Regression

Specification: `log(sale_price_eur) ~ nearest_transit_km + C(postcode) + C(sale_year) + is_new_build` on locality-matched Dublin sales across **{fe_log_2024['n_postcodes']}** multi-locality postcodes (**{fe_log_2024['n_localities']}** suburbs).

- **Raw uncontrolled gap (`<1.5 km` vs `>4.0 km`, 2024+ second-hand):** **`+€{raw_transit_gap_eur:,.0f}`**
- **Controlled within-postcode FE (2024+, n={fe_log_2024['n_obs']:,}):** `dist_to_transit` = `{fe_log_2024['dist_coef']:+.4f}` (`{controlled_pct_per_km_2024:+.2f}%` per km, `t = {fe_log_2024['dist_t']}`, `p = {fe_log_2024['dist_p']}`, `R² = {fe_log_2024['r2']:.4f}`), or `€{controlled_eur_per_km_2024:+,.0f}/km` in level OLS (implied 2.5 km closer = **`€{controlled_2_5km_gap_eur:+,.0f}`**).
- **Controlled within-postcode FE (All years 2010–2026, n={fe_log_all['n_obs']:,}):** `dist_to_transit` = `{fe_log_all['dist_coef']:+.4f}` (`{fixed_effects_summary['all_years_2010_2026']['pct_per_km']:+.2f}%` per km, `t = {fe_log_all['dist_t']}`, `R² = {fe_log_all['r2']:.4f}`).

## 4. Residual Diagnosis & Omitted PPR Attributes
Ireland's public Property Price Register omits **internal floor area (sq.m.)**, **bedroom count**, **BER energy rating**, and **property condition**. Even after removing macro inflation with HPM09, ~{residual_diagnosis['unexplained_log_variance_pct']:.1f}% of log-price variance remains within-postcode physical heterogeneity.
""", encoding="utf-8")

    # Summary JSON & Interactive Dashboard (including Residual Diagnosis Panel!)
    latest_yr = int(annual["sale_year"].max())
    latest_med = float(annual[annual["sale_year"] == latest_yr]["median_price_eur"].iloc[0])
    top_area = area_kpis.dropna(subset=["median_price_eur"]).iloc[0]

    bundle = {
        "kpis": {
            "total_dublin_sales": int(len(dub)),
            "ml_rows": int(len(ml_df)),
            "match_rate_pct": round(100 * (eircode_matched + addr_matched) / len(dub), 1),
            "latest_year": latest_yr,
            "latest_median_eur": latest_med,
            "dublin_rent_2025_eur": round(dub_rent_2025, 2),
            "best_model": f"{best_name} (HPM09-Detrended)",
            "best_holdout_mae": holdout_det[best_name]["holdout_mae_eur"],
            "best_holdout_r2": holdout_det[best_name]["holdout_r2_log"],
            "raw_xgb_holdout_mae": holdout_raw["XGBoost"]["holdout_mae_eur"],
            "raw_xgb_holdout_r2": holdout_raw["XGBoost"]["holdout_r2_log"],
            "detrended_xgb_holdout_mae": holdout_det["XGBoost"]["holdout_mae_eur"],
            "detrended_xgb_holdout_r2": holdout_det["XGBoost"]["holdout_r2_log"],
            "top_area_label": f"{top_area['area_code']} (€{top_area['median_price_eur']/1000:,.0f}k)",
            "transit_premium_eur": raw_transit_gap_eur,
            "fe_controlled_2_5km_eur": controlled_2_5km_gap_eur,
            "fe_controlled_pct_per_km": controlled_pct_per_km_2024,
            "luas_stops": int(len(luas_df)),
            "rail_stops": int(len(rail_dub)),
        },
        "annual": annual.to_dict(orient="records"),
        "areas": area_kpis.dropna(subset=["median_price_eur"]).to_dict(orient="records"),
        "models": [
            {
                "name": m,
                "raw_mae": holdout_raw[m]["holdout_mae_eur"],
                "raw_r2": holdout_raw[m]["holdout_r2_log"],
                "raw_bias": holdout_raw[m]["holdout_median_bias_eur"],
                "det_mae": holdout_det[m]["holdout_mae_eur"],
                "det_r2": holdout_det[m]["holdout_r2_log"],
                "det_bias": holdout_det[m]["holdout_median_bias_eur"],
            }
            for m in mnames
        ],
        "fixed_effects": fixed_effects_summary,
        "shap_top": shap_top,
        "residual_diagnosis": residual_diagnosis,
    }
    (REP_DIR / "summary_metrics.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    dj = json.dumps(bundle)
    (DASH_DIR / "index.html").write_text(f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dublin Property Value &amp; Transit Premium Engine</title>
<style>
  :root {{
    --bg:#f5f5f7; --surface:#ffffff; --muted-bg:#f8fafc; --text:#1d1d1f; --muted:#6e6e73;
    --border:rgba(15,23,42,0.08); --navy:#1d3557; --teal:#0f766e; --blue:#0071e3; --amber:#d97706; --coral:#d93025;
    --shadow:0 1px 2px rgba(15,23,42,0.04),0 8px 24px rgba(15,23,42,0.04);
  }}
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","Inter","Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--text);padding:26px 20px 42px;line-height:1.45;-webkit-font-smoothing:antialiased}}
  .wrap{{max-width:1220px;margin:0 auto}}
  .top{{display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:12px;margin-bottom:22px}}
  .eyebrow{{font-size:0.74rem;font-weight:600;text-transform:uppercase;letter-spacing:0.06em;color:var(--teal);margin-bottom:4px}}
  h1{{font-size:1.75rem;font-weight:700;letter-spacing:-0.025em;color:var(--text)}}
  .sub{{font-size:0.9rem;color:var(--muted);margin-top:3px}}
  .pill{{background:var(--surface);border:1px solid var(--border);padding:7px 14px;border-radius:999px;font-size:0.78rem;font-weight:600}}
  .kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:14px;margin-bottom:18px}}
  .kpi{{background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:16px 18px;box-shadow:var(--shadow)}}
  .lbl{{font-size:0.72rem;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:0.04em}}
  .val{{font-size:1.42rem;font-weight:700;margin-top:5px;letter-spacing:-0.02em;font-variant-numeric:tabular-nums}}
  .kpi.teal .val{{color:var(--teal)}} .kpi.amber .val{{color:var(--amber)}} .kpi.blue .val{{color:var(--blue)}}
  .hint{{font-size:0.76rem;color:var(--muted);margin-top:3px}}
  .grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px}}
  @media(max-width:880px){{.grid{{grid-template-columns:1fr}}}}
  .card{{background:var(--surface);border:1px solid var(--border);border-radius:18px;padding:20px;box-shadow:var(--shadow)}}
  .full{{grid-column:1 / -1}}
  h2{{font-size:1.02rem;font-weight:650;color:var(--text);margin-bottom:4px}}
  .cnote{{font-size:0.8rem;color:var(--muted);margin-bottom:12px}}
  input{{padding:7px 12px;border:1px solid rgba(15,23,42,0.16);border-radius:10px;font-size:0.84rem;margin-bottom:10px;width:280px;background:var(--muted-bg)}}
  table{{width:100%;border-collapse:collapse;font-size:0.82rem}}
  th,td{{padding:8px 8px;border-bottom:1px solid var(--border);text-align:left}}
  th{{color:var(--muted);font-size:0.72rem;font-weight:600;text-transform:uppercase;letter-spacing:0.03em}}
  tr:last-child td{{border-bottom:none}}
  td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}
  .bar{{display:flex;align-items:center;gap:8px;margin-bottom:7px;font-size:0.81rem}}
  .bl{{width:170px;flex-shrink:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:500}}
  .bt{{flex:1;background:#eef1f5;height:11px;border-radius:999px;overflow:hidden}}
  .bf{{height:100%;background:var(--teal);border-radius:999px}}
  .bv{{width:54px;text-align:right;font-variant-numeric:tabular-nums;font-weight:600}}
  .diag-grid{{display:grid;grid-template-columns:1.15fr 1fr;gap:18px;align-items:start}}
  @media(max-width:880px){{.diag-grid{{grid-template-columns:1fr}}}}
  .omit-item{{background:var(--muted-bg);border:1px solid var(--border);border-radius:12px;padding:11px 13px;margin-bottom:8px}}
  .omit-item strong{{display:block;font-size:0.84rem;color:var(--navy);margin-bottom:2px}}
  .omit-item span{{font-size:0.79rem;color:var(--muted)}}
  .fe-box{{background:#f0fdfa;border:1px solid #99f6e4;border-radius:14px;padding:14px 16px;margin-top:12px;font-size:0.83rem}}
  .foot{{text-align:center;font-size:0.77rem;color:var(--muted);margin-top:16px}}
</style></head>
<body><div class="wrap">
  <div class="top">
    <div>
      <div class="eyebrow">PSRA PPR &middot; TFI GTFS &middot; CSO HPM09 &amp; RIA02</div>
      <h1>Dublin Property Value &amp; Transit Premium Engine</h1>
      <div class="sub">HPM09-detrended gradient boosting, within-postcode fixed-effects hedonic regression, SHAP explainability, and 2025–2026 residual diagnosis.</div>
    </div>
    <span class="pill">259k+ Dublin Sales &middot; 2010–2026</span>
  </div>
  <div class="kpis" id="kpis"></div>
  <div class="grid">
    <div class="card">
      <h2>Temporal Holdout (2025–2026): Raw vs HPM09-Detrended</h2>
      <div class="cnote">Detrending target by CSO HPM09 removes post-2024 macro inflation bias for tree ensembles.</div>
      <table id="mTbl"></table>
      <div class="fe-box" id="feBox"></div>
    </div>
    <div class="card">
      <h2>Top SHAP Feature Importance (Detrended XGBoost)</h2>
      <div class="cnote">Mean |SHAP| contribution on log(price / HPM09) scale.</div>
      <div id="shapBars"></div>
    </div>
    <div class="card full">
      <h2>Residual Diagnosis Panel (2025–2026 Holdout Sales)</h2>
      <div class="cnote" id="diagSubtitle"></div>
      <div class="diag-grid">
        <div>
          <svg id="scatterSvg" viewBox="0 0 560 320" style="width:100%;height:auto;background:#f8fafc;border:1px solid var(--border);border-radius:14px;"></svg>
        </div>
        <div>
          <div style="font-size:0.8rem;font-weight:650;color:var(--text);margin-bottom:8px;text-transform:uppercase;letter-spacing:0.04em;">Why Residuals Persist: Omitted PPR Attributes</div>
          <div id="omitList"></div>
        </div>
      </div>
    </div>
    <div class="card full">
      <h2>Dublin Area Explorer (2025+ Median Price, Transit Proximity &amp; Gross Yield)</h2>
      <input id="filterBox" placeholder="Filter postcode or town (e.g. D04, D15, Swords)..." />
      <table id="aTbl"></table>
    </div>
  </div>
  <div class="foot">Official Irish Public Open Data &middot; PSRA PPR + TFI GTFS + CSO HPM09 &amp; RIA02</div>
</div>
<script>
const D = {dj}, K = D.kpis, FE = D.fixed_effects, RD = D.residual_diagnosis;
const eur = n => "€" + Math.round(n).toLocaleString("en-IE");
const signEur = n => (n >= 0 ? "+" : "-") + "€" + Math.abs(Math.round(n)).toLocaleString("en-IE");

document.getElementById("kpis").innerHTML = [
  ["", "Dublin PPR Sales", K.total_dublin_sales.toLocaleString(), `${{K.match_rate_pct}}% matched to D01–D24/town`],
  ["teal", `${{K.latest_year}} Median Price`, eur(K.latest_median_eur), `Highest area: ${{K.top_area_label}}`],
  ["teal", "Detrended XGB R²", K.detrended_xgb_holdout_r2.toFixed(3), `vs ${{K.raw_xgb_holdout_r2.toFixed(3)}} raw (2025+ holdout)`],
  ["blue", "Detrended XGB MAE", eur(K.detrended_xgb_holdout_mae), `vs ${{eur(K.raw_xgb_holdout_mae)}} raw holdout`],
  ["amber", "Raw vs Controlled Gap", signEur(K.transit_premium_eur), `Within-postcode FE (2.5km): ${{signEur(K.fe_controlled_2_5km_eur)}}`],
  ["", "Transit Stops Joined", `${{K.luas_stops}} Luas / ${{K.rail_stops}} Rail`, `Dublin 2025 rent: ${{eur(K.dublin_rent_2025_eur)}}/mo`],
].map(([c,l,v,h])=>`<div class="kpi ${{c}}"><div class="lbl">${{l}}</div><div class="val">${{v}}</div><div class="hint">${{h}}</div></div>`).join("");

document.getElementById("mTbl").innerHTML = `<tr><th>Model</th><th class="num">Raw MAE</th><th class="num">Raw R²</th><th class="num">Detrended MAE</th><th class="num">Detrended R²</th></tr>` +
  D.models.map(m=>`<tr><td><strong>${{m.name}}</strong></td><td class="num">${{eur(m.raw_mae)}}</td><td class="num">${{m.raw_r2.toFixed(3)}}</td><td class="num"><strong>${{eur(m.det_mae)}}</strong></td><td class="num"><strong style="color:var(--teal)">${{m.det_r2.toFixed(3)}}</strong></td></tr>`).join("");

document.getElementById("feBox").innerHTML = `<strong>Within-Postcode Fixed-Effects Hedonic Check (2024+, n=${{FE.recent_2024_plus.log_model.n_obs.toLocaleString()}}):</strong><br>
Raw uncontrolled gap (&lt;1.5km vs &gt;4km): <strong>${{signEur(FE.raw_uncontrolled_gap_eur)}}</strong> &rarr; Controlling for postcode &amp; year FE across ${{FE.recent_2024_plus.log_model.n_localities}} Dublin suburbs: <strong>${{FE.recent_2024_plus.pct_per_km.toFixed(2)}}%/km</strong> (${{signEur(FE.recent_2024_plus.implied_2_5km_closer_eur)}} per 2.5km closer, t=${{FE.recent_2024_plus.log_model.dist_t}}).`;

const maxS = Math.max(...D.shap_top.map(s=>s.mean_abs_shap));
document.getElementById("shapBars").innerHTML = D.shap_top.slice(0,10).map(s=>
  `<div class="bar"><span class="bl" title="${{s.feature}}">${{s.feature}}</span><div class="bt"><div class="bf" style="width:${{(100*s.mean_abs_shap/maxS).toFixed(1)}}%"></div></div><span class="bv">${{s.mean_abs_shap.toFixed(3)}}</span></div>`
).join("");

document.getElementById("diagSubtitle").textContent =
  `Detrended XGBoost on ${{RD.n_holdout_sales.toLocaleString()}} out-of-time 2025–2026 sales: median bias improved from ${{signEur(RD.raw_xgb_median_bias_eur)}} (raw) to ${{signEur(RD.detrended_xgb_median_bias_eur)}} (detrended); P50 abs error ${{eur(RD.p50_abs_err_eur)}}, P90 ${{eur(RD.p90_abs_err_eur)}}. Remaining ~${{RD.unexplained_log_variance_pct}}% log-variance reflects omitted PPR physical attributes.`;

// Render Predicted vs Actual SVG Scatter
(function renderScatter() {{
  const svg = document.getElementById("scatterSvg");
  const W = 560, H = 320, padL = 58, padR = 18, padT = 18, padB = 40;
  const maxV = 1500000;
  const sx = v => padL + (Math.min(v, maxV) / maxV) * (W - padL - padR);
  const sy = v => (H - padB) - (Math.min(v, maxV) / maxV) * (H - padT - padB);
  let out = "";
  [0, 500000, 1000000, 1500000].forEach(t => {{
    const x = sx(t), y = sy(t);
    out += `<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    out += `<text x="${{padL-6}}" y="${{y+4}}" text-anchor="end" font-size="10" fill="#64748b">€${{t/1000}}k</text>`;
    out += `<text x="${{x}}" y="${{H-padB+16}}" text-anchor="middle" font-size="10" fill="#64748b">€${{t/1000}}k</text>`;
  }});
  out += `<line x1="${{sx(0)}}" y1="${{sy(0)}}" x2="${{sx(maxV)}}" y2="${{sy(maxV)}}" stroke="#0f766e" stroke-width="1.5" stroke-dasharray="5,4"/>`;
  RD.scatter_sample.forEach(p => {{
    if (p.actual <= maxV && p.predicted <= maxV) {{
      const col = Math.abs(p.residual) > 250000 ? "#d93025" : "#1d3557";
      out += `<circle cx="${{sx(p.predicted).toFixed(1)}}" cy="${{sy(p.actual).toFixed(1)}}" r="2.7" fill="${{col}}" fill-opacity="0.52"><title>${{p.area}} (${{p.year}}): Pred ${{eur(p.predicted)}} vs Actual ${{eur(p.actual)}}</title></circle>`;
    }}
  }});
  out += `<text x="${{(W+padL-padR)/2}}" y="${{H-6}}" text-anchor="middle" font-size="11" font-weight="600" fill="#1d3557">Predicted Sale Price (HPM09-Detrended XGBoost)</text>`;
  out += `<text x="14" y="${{(H-padB+padT)/2}}" text-anchor="middle" font-size="11" font-weight="600" fill="#1d3557" transform="rotate(-90 14 ${{(H-padB+padT)/2}})">Actual Sale Price (€)</text>`;
  svg.innerHTML = out;
}})();

document.getElementById("omitList").innerHTML = RD.omitted_ppr_attributes.map(o =>
  `<div class="omit-item"><strong>${{o.attribute}}</strong><span>${{o.impact}}</span></div>`
).join("");

function renderAreas(q=""){{
  const ql = q.toLowerCase();
  const rows = D.areas.filter(a => a.area_code.toLowerCase().includes(ql) || a.area_name.toLowerCase().includes(ql));
  document.getElementById("aTbl").innerHTML = `<tr><th>Code</th><th>Area</th><th class="num">Sales 25+</th><th class="num">Median Price</th><th class="num">Luas (km)</th><th class="num">Rail (km)</th><th class="num">Trips/day (2.5km)</th><th class="num">Est. Gross Yield</th></tr>` +
    rows.map(a=>`<tr><td><strong>${{a.area_code}}</strong></td><td>${{a.area_name}}</td><td class="num">${{a.sales_2025_plus}}</td><td class="num"><strong>${{eur(a.median_price_eur)}}</strong></td><td class="num">${{a.nearest_luas_km.toFixed(1)}}</td><td class="num">${{a.nearest_rail_km.toFixed(1)}}</td><td class="num">${{a.daily_transit_trips_2_5km.toLocaleString()}}</td><td class="num">${{a.est_gross_yield_pct.toFixed(2)}}%</td></tr>`).join("");
}}
renderAreas();
document.getElementById("filterBox").addEventListener("input", e => renderAreas(e.target.value));
</script></body></html>""", encoding="utf-8")

    print(
        f"Pipeline complete: {len(dub):,} Dublin sales ({len(ml_df):,} ML-ready) | "
        f"XGB Raw Holdout MAE €{holdout_raw['XGBoost']['holdout_mae_eur']:,.0f} R2={holdout_raw['XGBoost']['holdout_r2_log']:.4f} -> "
        f"HPM09-Detrended MAE €{holdout_det['XGBoost']['holdout_mae_eur']:,.0f} R2={holdout_det['XGBoost']['holdout_r2_log']:.4f}"
    )


if __name__ == "__main__":
    main()
