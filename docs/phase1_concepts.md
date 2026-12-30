# Phase 1 Concepts — Plain-English Guide

> **Goal:** Understand *why* every tool and design choice in Phase 1 exists, without drowning in jargon. If you can explain these 4 ideas in your own words, you can already defend your data engineering pipeline in any interview.

---

## 1. Why Polars (`LazyFrame`) Instead of Pandas?
Imagine reading a giant Walmart spreadsheet with **30,490 products × 1,941 days** (~60 million rows once unpivoted!).
- **Pandas** loads the *entire* giant table into RAM right away and runs mostly on 1 CPU core. On a laptop, it often freezes or crashes with `MemoryError`.
- **Polars** is built in Rust on Apache Arrow, uses all your CPU cores, and with **`LazyFrame` (`scan_csv`)** it makes a *smart game plan* before reading data.
- **Our key trick in `m5_loader.py`:** We **filter FIRST** (pick 1 store or 1 state) and **unpivot SECOND** (`d_1..d_1941` wide → tall rows). That cuts memory usage by 90%+!

## 2. Why Parquet + DuckDB Instead of Saving Big CSVs?
- **CSV** stores everything as plain text, forgets data types (dates turn back into strings!), and reads slowly.
- **Parquet** compresses data column-by-column, remembers exact types (`Date`, `Float32`, `Int8`), and is typically **5–10× smaller and faster**.
- **DuckDB** is like "SQLite for analytics" — a single local file (`conformal_demand.duckdb`) that runs blazing-fast SQL queries directly over our Gold Parquet tables with zero server setup.

## 3. Why Pandera Schema Contracts?
ML models fail *silently* when bad data sneaks in (e.g., negative sales returns, duplicate `(item, date)` rows, or `snap = 2`).
- **Pandera** acts like a bouncer at the door of our Gold layer (`schemas.py`).
- If anything violates our contract (`sales < 0`, duplicate keys, `unit_cost > selling_price`), the pipeline **crashes loudly right away** instead of poisoning LightGBM and ACI hours later.

## 4. Why Build Synthetic-First (With an Injected Regime Shift)?
- Anyone cloning your GitHub repo can run `uv run python scripts/run_etl.py --source synthetic` in **~2 seconds** without creating a Kaggle account.
- Better yet, our synthetic generator **deliberately injects a regime shift** (higher average sales + much wilder swings) in the final 90 days (`is_regime_shift = 1`). That gives us a controlled lab experiment in **Phase 3** to visually prove *Adaptive Conformal Inference (ACI)* adapts while static intervals fail.
- And because `synthetic.py` and `m5_loader.py` pass the **exact same Pandera contract** (tested in `tests/test_m5_loader.py`), swapping in real Walmart M5 data later requires **zero code changes** downstream.

---

## Which File Does What?
- `configs/data_config.yaml` — All knobs (paths, seed, number of stores/SKUs, regime shift length) in one place.
- `src/conformal_demand/data/schemas.py` — The Gold table rules (`SalesDailySchema`, `ItemsDimSchema`).
- `src/conformal_demand/data/synthetic.py` — Generates realistic M5-shaped retail sales (zeros, weekends, SNAP, holidays, prices, regime shift).
- `src/conformal_demand/data/m5_loader.py` — Loads real Walmart M5 CSVs lazily and maps them to the exact same Gold schema.
- `src/conformal_demand/data/storage.py` — Validates data, builds the `items_dim` catalog, writes Parquet, and loads DuckDB.
- `scripts/run_etl.py` — One-command CLI tying everything together.

---

## Quick 3-Question Self-Check (Interview & Viva Practice)

1. **In `m5_loader.py`, why do we filter by `store_id` / `state_id` *before* calling `unpivot()`?**
   <details><summary>Show Answer</summary>Because unpivoting 1,941 daily columns multiplies the row count by nearly 2,000×. Filtering first ensures we only expand the rows we actually need, saving gigabytes of RAM.</details>

2. **Why did we enforce the exact same Pandera schema for both `synthetic` and `m5`?**
   <details><summary>Show Answer</summary>So every downstream phase (features, LightGBM, ACI, Newsvendor optimizer, FastAPI) is completely source-agnostic — CI tests run on fast synthetic data while thesis benchmarks run on real M5 with zero pipeline rewrites.</details>

3. **Why did we pin the project to Python 3.12 instead of the latest Python 3.14?**
   <details><summary>Show Answer</summary>Data/ML packages like LightGBM, MLflow, and Evidently often lag behind brand-new Python releases for prebuilt Windows binaries. Pinning to 3.12 via `uv` keeps installs fast, stable, and reproducible.</details>
