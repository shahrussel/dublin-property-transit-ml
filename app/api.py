"""FastAPI inference service — Dublin Property Value & Transit Premium Engine."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
MOD = ROOT / "models"

app = FastAPI(title="Dublin Property Value API", version="2.0.0")
model = joblib.load(MOD / "dublin_price_model.joblib")
areas = json.loads((MOD / "area_lookup.json").read_text())
meta = json.loads((MOD / "model_metadata.json").read_text())


class PredictRequest(BaseModel):
    area_code: str = Field(..., examples=["D04"])
    sale_year: int = Field(2026, ge=2010, le=2027)
    sale_month: int = Field(6, ge=1, le=12)
    is_new_build: bool = False


@app.get("/health")
def health():
    return {
        "status": "ok",
        "areas_loaded": len(areas),
        "target_mode": meta.get("target_mode", "raw"),
    }


@app.post("/predict")
def predict(req: PredictRequest):
    code = req.area_code.upper().strip()
    if code not in areas:
        raise HTTPException(status_code=404, detail=f"Unknown area_code '{code}'. Valid: {sorted(areas.keys())}")
    info = areas[code]
    ym = f"{req.sale_year:04d}-{req.sale_month:02d}"
    hpm09_val = float(meta.get("hpm09_by_ym", {}).get(ym, meta.get("latest_hpm09_value", 180.2)))
    row = pd.DataFrame([{
        "sale_year": req.sale_year,
        "sale_month": req.sale_month,
        "is_new_build": int(req.is_new_build),
        "vat_exclusive": int(req.is_new_build),
        "has_eircode": 1,
        "lat": info["lat"],
        "lon": info["lon"],
        "dist_city_centre_km": info["dist_city_centre_km"],
        "nearest_luas_km": info["nearest_luas_km"],
        "nearest_rail_km": info["nearest_rail_km"],
        "transit_stops_2_5km": info["transit_stops_2_5km"],
        "daily_transit_trips_2_5km": info["daily_transit_trips_2_5km"],
        "area_code": code,
    }])
    raw_pred = float(model.predict(row)[0])
    if meta.get("target_mode") == "hpm09_detrended":
        pred_eur = round(float(np.exp(raw_pred) * hpm09_val), 0)
    else:
        pred_eur = round(float(np.expm1(raw_pred)), 0)
    return {
        "area_code": code,
        "area_name": info["area_name"],
        "target_mode": meta.get("target_mode", "raw"),
        "hpm09_index_used": hpm09_val,
        "predicted_price_eur": pred_eur,
        "area_median_2025_plus_eur": info["median_price_2025_plus"],
        "nearest_luas_km": info["nearest_luas_km"],
        "nearest_rail_km": info["nearest_rail_km"],
        "caveat": "Postcode-and-transit baseline only; PPR lacks floor area, bedrooms, BER rating, and condition.",
    }
