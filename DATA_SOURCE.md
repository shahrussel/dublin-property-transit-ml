# Data Sources & Provenance

- **Sources:** Official Irish public open data (no synthetic records).
- **Refreshed At:** 2026-12-30 17:43 UTC
- **Datasets:**
  1. **Property Price Register Ireland (`PPR-ALL.csv`)** — PSRA ([propertypriceregister.ie](https://www.propertypriceregister.ie/)), Open Data (`cp1252`). Filtered to **County Dublin** (`259,102` of `827,016` total Irish sales, through `2026-12-18`).
  2. **Transport for Ireland GTFS** (`GTFS_LUAS.zip`, `GTFS_Irish_Rail.zip`) — National Transport Authority ([transportforireland.ie](https://www.transportforireland.ie/transitData/Data/)).
  3. **CSO / RTB `RIA02.csv`** — Annual Average Monthly Rent (Dublin 2025: **€2,158.80/mo**).
  4. **CSO `HPM09.csv`** — Dublin Residential Property Price Index (Base 2015=100, through `2026-10` = `180.2`), used for HPM09-detrended target modelling.

| File | Size | SHA-256 |
|---|---:|---|
| `PPR-ALL.csv` | 107.95 MB | `d887dff9f96de8f996e98c652825768510823e8a7fd79e08ceaae753c267809f` |
| `RIA02.csv` | 44.16 MB | `2a8a789deda5642c442aed75b3fb77970b4157fa2e859717c18d4dcf3c53658a` |
| `HPM09.csv` | 2.84 MB | `4f937d47631ed9c2f9b9150302f1730b78523c144d02c72f48c20bf2379d15e8` |
| `GTFS_LUAS.zip` | 2.14 MB | `bd1a7430378b81c155c0a9c56daf20ca5571ab9689ad660df7aba421a373b1b8` |
| `GTFS_Irish_Rail.zip` | 6.9 MB | `4fab4035ab7bfe27b107ebcbb06d4ae584d652f091bc5b800c2130b552b317f8` |
