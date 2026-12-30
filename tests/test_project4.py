#!/usr/bin/env python3
"""Unit tests for the Dublin Property Value & Transit Premium Engine."""
import json
import sqlite3
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "processed" / "dublin_property_dw.sqlite"
MODEL = ROOT / "models" / "dublin_price_model.joblib"
META = ROOT / "models" / "model_metadata.json"
DIAG = ROOT / "models" / "residual_diagnosis.json"


class TestDublinPropertyEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert DB.exists(), f"Missing DB: {DB}"
        cls.conn = sqlite3.connect(DB)

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    def s(self, sql):
        return self.conn.execute(sql).fetchone()[0]

    def test_dublin_volume_and_provenance(self):
        self.assertGreater(self.s("SELECT COUNT(*) FROM fact_sales"), 200_000)
        ds = (ROOT / "DATA_SOURCE.md").read_text()
        self.assertIn("SHA-256", ds)
        self.assertIn("PPR-ALL.csv", ds)
        self.assertIn("HPM09.csv", ds)

    def test_no_orphan_date_or_property_type(self):
        self.assertEqual(
            self.s("SELECT COUNT(*) FROM fact_sales f LEFT JOIN dim_date d ON f.date_key=d.date_key WHERE d.date_key IS NULL"),
            0,
        )
        self.assertEqual(
            self.s("SELECT COUNT(*) FROM fact_sales f LEFT JOIN dim_property_type p ON f.property_type_key=p.property_type_key WHERE p.property_type_key IS NULL"),
            0,
        )

    def test_areas_have_real_gtfs_distances(self):
        self.assertGreaterEqual(self.s("SELECT COUNT(*) FROM dim_area"), 25)
        self.assertEqual(self.s("SELECT COUNT(*) FROM dim_area WHERE nearest_luas_km < 0 OR nearest_rail_km < 0"), 0)

    def test_summary_matches_sqlite_count(self):
        sm = json.loads((ROOT / "reports" / "summary_metrics.json").read_text())
        self.assertEqual(sm["kpis"]["total_dublin_sales"], self.s("SELECT COUNT(*) FROM fact_sales"))
        self.assertTrue(MODEL.exists())
        self.assertGreater(MODEL.stat().st_size, 50_000)

    def test_hpm09_detrending_improves_tree_temporal_holdout(self):
        meta = json.loads(META.read_text())
        self.assertEqual(meta["target_mode"], "hpm09_detrended")
        raw_xgb = meta["holdout_results_raw"]["XGBoost"]
        det_xgb = meta["holdout_results_detrended"]["XGBoost"]
        # Detrending with HPM09 should improve XGBoost out-of-time 2025+ R2(log) and reduce MAE
        self.assertGreater(det_xgb["holdout_r2_log"], raw_xgb["holdout_r2_log"])
        self.assertLess(det_xgb["holdout_mae_eur"], raw_xgb["holdout_mae_eur"])
        self.assertLess(abs(det_xgb["holdout_median_bias_eur"]), abs(raw_xgb["holdout_median_bias_eur"]))

    def test_within_postcode_fixed_effects_outputs_present(self):
        meta = json.loads(META.read_text())
        fe = meta["fixed_effects_hedonic"]
        self.assertIn("recent_2024_plus", fe)
        self.assertIn("all_years_2010_2026", fe)
        rec = fe["recent_2024_plus"]
        self.assertGreater(rec["log_model"]["n_obs"], 5_000)
        self.assertGreaterEqual(rec["log_model"]["n_postcodes"], 10)
        self.assertGreaterEqual(rec["log_model"]["n_localities"], 30)
        self.assertIn("dist_coef", rec["log_model"])
        self.assertIn("dist_t", rec["log_model"])

    def test_residual_diagnosis_artifact_complete(self):
        self.assertTrue(DIAG.exists(), f"Missing {DIAG}")
        diag = json.loads(DIAG.read_text())
        self.assertGreater(diag["n_holdout_sales"], 10_000)
        self.assertGreaterEqual(len(diag["scatter_sample"]), 100)
        self.assertGreaterEqual(len(diag["omitted_ppr_attributes"]), 3)
        attrs_text = " ".join(a["attribute"] for a in diag["omitted_ppr_attributes"]).lower()
        self.assertIn("floor area", attrs_text)
        self.assertIn("ber", attrs_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
