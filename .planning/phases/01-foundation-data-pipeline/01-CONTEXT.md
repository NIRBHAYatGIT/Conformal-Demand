# Phase 1 Context — Foundation, Data Pipeline & Zero-Leakage DuckDB Store

> **Phase:** 1 of 7  
> **Status:** Context Locked  
> **Date:** 2026-12-30  
> **Covers:** `REQ-DATA-01`, `REQ-DATA-02`, `REQ-DATA-03`, `REQ-DATA-04`

---

## 1. Locked Implementation Decisions

| Area | Decision | Rationale |
| :--- | :--- | :--- |
| **Data Source Strategy** | **Synthetic-first** now, with a **pluggable real M5 CSV loader** ready to swap in seamlessly | Zero Kaggle setup friction, runs in seconds on CPU, lets us inject controlled holiday & regime-shift spikes to verify ACI later; identical Gold schema for both synthetic and real M5 |
| **M5 Default Scope** | **`sample`**: 1 store, ~300 SKUs for fast dev/iteration<br>**`state`**: 1 full state (~3,000 SKUs) for final thesis benchmarks<br>*(configurable via YAML / CLI flag)* | Avoids OOM on 8–16 GB RAM laptops while keeping thesis benchmarks statistically credible and hierarchical |
| **Environment & Packaging** | **`uv`** + `pyproject.toml` + `uv.lock` + `ruff` | Blazing-fast installs, deterministic lockfile, industry-standard modern Python tooling (note: if `uv` isn't installed yet, Phase 1 plan checks/installs it or falls back gracefully) |
| **Learning Style** | **Plain-English concept guide** (`docs/phase1_concepts.md`) + clearly commented core logic + **quick 3-question walkthrough quiz** at phase wrap-up | Ensures the user understands every design choice and can defend the architecture in interviews and thesis viva |

---

## 2. Canonical Gold Data Contract (Shared by Synthetic & M5!)
Both generators (`synthetic` and `m5`) MUST produce the exact same **Gold** schema in Parquet + DuckDB so downstream phases (features, LightGBM, ACI, Newsvendor, FastAPI) never care which source ran:

- **`sales_daily`** (Gold fact table):
  - `id` (`Utf8`): e.g. `FOODS_1_001_CA_1`
  - `item_id` (`Utf8`)
  - `dept_id` (`Utf8`)
  - `cat_id` (`Utf8`)
  - `store_id` (`Utf8`)
  - `state_id` (`Utf8`)
  - `date` (`Date`)
  - `d_idx` (`Int32`): integer day index (`1..T`)
  - `sales` (`Float32`): daily unit sales (`>= 0`)
  - `sell_price` (`Float32`, nullable when item not yet on shelf)
  - `wday` (`Int8`, `1..7`), `month` (`Int8`, `1..12`), `year` (`Int16`)
  - `event_name_1` (`Utf8`, nullable), `event_type_1` (`Utf8`, nullable)
  - `snap` (`Int8`, `0` or `1` — state-specific SNAP indicator!)
  - `is_regime_shift` (`Int8`, `0` or `1` — ground-truth flag populated on synthetic data for calm vs. shift diagnostics; `0` or holiday-tagged on M5)
- **`items_dim`** (catalog lookup table for FastAPI `/items` and UI):
  - `id`, `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`, `mean_daily_sales`, `zero_sales_pct`, `avg_price`, `unit_cost`, `selling_price`

---

## 3. Specific Constraints & Guardrails
- **Synthetic Data Realism:** Must mimic real M5 characteristics — integer/count-like sales, intermittent zeros, weekly seasonality (Fri–Sun bumps), SNAP-style monthly bumps, price elasticity, and **explicit injected regime shifts** (volatility jump + mean shift in the final evaluation window) so Phase 3 visually proves ACI beats static Split CP.
- **Memory Safety:** Polars `LazyFrame` pipeline (`scan_csv` → melt/unpivot → join → `sink_parquet` / batched write) + DuckDB tables registered directly over Gold Parquet files.
- **Pandera Schema Validation:** Fail loudly if negative sales, duplicate `(id, date)` keys, invalid dates, or out-of-range `wday`/`month`/`snap` appear.
- **No Premature Complexity:** Defer feature lags/rolling windows to **Phase 2**, ML models to **Phase 2**, ACI math to **Phase 3**, and FastAPI to **Phase 5**.

---

## 4. Deferred Ideas (Do Not Build in Phase 1)
- Automated Kaggle API downloader (manual CSV placement + clear README instructions + CLI path flag is cleaner and avoids credential leakage).
- Streaming Kafka/Redpanda ingestion (explicitly out of scope for batch retail supply chains).
- Multi-state / all-10-store distributed ingestion.

---

## 5. Ready For
- **Next step:** `/gsd-plan-phase 1` — create exact file-by-file execution plan (`01-PLAN.md`) and verify local Python/`uv` tooling before writing code.
