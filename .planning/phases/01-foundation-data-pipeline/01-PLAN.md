# Phase 1 Plan — Foundation, Data Pipeline & Zero-Leakage DuckDB Store

> **Phase:** 1 of 7  
> **Source Context:** `01-CONTEXT.md`  
> **Requirements Covered:** `REQ-DATA-01`, `REQ-DATA-02`, `REQ-DATA-03`, `REQ-DATA-04`  
> **Decomposition:** Tracer-first (vertical slice verified end-to-end before adding M5 loader, CLI, tests, and concept doc)  
> **Environment Facts Checked:** `uv 0.12.5`, `git 2.55.0`, system `Python 3.14.6` → **pin project to Python 3.12 via `uv`** to guarantee prebuilt Windows wheels for `lightgbm`, `mlflow`, `evidently`, `duckdb`, and `polars`.

---

## Goal (User-Visible Outcome)
Running one command (`uv run python scripts/run_etl.py --source synthetic`) produces **validated, schema-checked Gold Parquet tables + a queryable DuckDB database** containing realistic retail demand data (including intermittent zeros, weekly seasonality, SNAP bumps, price changes, and injected regime shifts) — and running the same command with `--source m5 --scope sample|state` produces the **exact same Gold schema** from real Walmart M5 CSVs.

---

## Task Breakdown (Execution Order)

### Task 1 — Project Scaffold, `uv` Environment & Git Init *(Tracer)*
- **Files:**
  - `pyproject.toml` — `requires-python = ">=3.11,<3.13"`, dependencies: `polars`, `duckdb`, `pyarrow`, `pandera[polars]`, `numpy`, `pyyaml`, `typer` (or `argparse`); dev deps: `pytest`, `ruff`.
  - `.python-version` — `3.12`
  - `.gitignore` — ignore `data/`, `.venv/`, `mlruns/`, `*.duckdb`, `__pycache__/`, `.pytest_cache/`.
  - `configs/data_config.yaml` — default paths, synthetic parameters (store count, SKU count, days, regime-shift window, seed), and M5 scope definitions (`sample`, `state`).
  - `src/conformal_demand/__init__.py`
  - `src/conformal_demand/config.py` — lightweight YAML config loader with `pathlib.Path` resolution.
- **Action:**
  - Initialize Git repo (`git init`) if not yet initialized.
  - Create `pyproject.toml` + `.python-version` and run `uv sync` (with Python 3.12).
  - Verify `ruff` and `pytest` execute cleanly inside `uv run`.
- **Reversibility:** Reversible (standard repo scaffold).
- **Acceptance Criteria:**
  - `uv run python --version` prints Python `3.12.x`.
  - `uv run python -c "import polars, duckdb, pandera.polars, yaml; print('ok')"` exits `0`.

---

### Task 2 — Canonical Gold Schemas & Pandera Validators *(Tracer)*
- **Files:**
  - `src/conformal_demand/data/__init__.py`
  - `src/conformal_demand/data/schemas.py`
- **Design:**
  - Define two **Pandera Polars `DataFrameModel` schemas** enforcing the locked `01-CONTEXT.md` contract:
    1. `SalesDailySchema` — `id`, `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`, `date`, `d_idx >= 1`, `sales >= 0`, `sell_price` (nullable, `> 0` when present), `wday` in `1..7`, `month` in `1..12`, `year`, `event_name_1` (nullable), `event_type_1` (nullable), `snap` in `{0, 1}`, `is_regime_shift` in `{0, 1}`.
    2. `ItemsDimSchema` — catalog lookup (`id`, `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`, `mean_daily_sales >= 0`, `zero_sales_pct` in `[0, 1]`, `avg_price > 0`, `unit_cost > 0`, `selling_price >= unit_cost`).
  - Add helper `validate_sales_daily(df: pl.DataFrame)` that runs Pandera checks **plus** composite uniqueness check on `(id, date)` (raises clear `ValueError` / `SchemaError` on duplicates).
  - Add helper `validate_items_dim(df: pl.DataFrame)` checking unique `id`.
- **Note on Polars LazyFrames:** Collect right at the Gold validation boundary before writing Parquet (per Pandera Polars best practice so data-level value checks actually execute!).
- **Reversibility:** Reversible (contracts are internal to v1 right now).

---

### Task 3 — Synthetic Retail Demand Generator + Gold Parquet & DuckDB Writer *(Tracer End-to-End)*
- **Files:**
  - `src/conformal_demand/data/synthetic.py` — vectorized NumPy/Polars generator producing M5-shaped data:
    - Defaults (fast dev): 2 stores (`CA_1`, `CA_2`), 60 SKUs across `FOODS`, `HOUSEHOLD`, `HOBBIES` (~120 series × 540 days ≈ ~65k rows — builds in `<2 seconds` on CPU!).
    - Realistic traits: base demand rate per SKU, **intermittent zero-heavy items** (Negative Binomial / Poisson + zero-inflation), **weekly Fri–Sun uplift**, **monthly SNAP bump**, **price changes with elasticity**, **holiday events**, and **explicit injected regime shift** in the final 90 days (volatility jump + mean shift flagged by `is_regime_shift = 1`) so Phase 3 vividly proves ACI adapts while static Split CP drops coverage!
    - Also computes SKU-level economics (`unit_cost`, `selling_price`, realistic margins) for Phase 4 Newsvendor optimization.
  - `src/conformal_demand/data/storage.py` — builds `items_dim` from `sales_daily`, runs Pandera validators, writes Gold Parquet (`data/gold/sales_daily.parquet`, `data/gold/items_dim.parquet`), and loads them into **DuckDB** (`data/gold/conformal_demand.duckdb`) with views/tables + indexes check.
  - `scripts/run_etl.py` — clean CLI supporting:
    - `--source synthetic|m5`
    - `--scope sample|state`
    - `--state CA` (default `CA`)
    - `--store CA_1` (default `CA_1`)
    - `--m5-dir data/raw/m5`
    - `--config configs/data_config.yaml`
- **Verify Tracer:**
  - Run `uv run python scripts/run_etl.py --source synthetic`
  - Inspect row counts, date range, null stats, zero-sales %, and `is_regime_shift` split directly from DuckDB via a quick Python check.

---

### Task 4 — Pluggable Real M5 Walmart Polars Lazy ETL *(Expansion)*
- **Files:**
  - `src/conformal_demand/data/m5_loader.py`
- **Design:**
  - Uses **Polars `LazyFrame`** (`pl.scan_csv`) for memory safety:
    - Reads `sales_train_evaluation.csv` (falls back to `sales_train_validation.csv` if only validation file is present).
    - Filters **before** unpivoting (`sample`: 1 store + first ~300 SKUs sorted deterministically; `state`: 1 full `state_id` ~3,049 SKUs) — critical memory optimization!
    - Unpivots wide `d_1..d_N` columns into long format (`d`, `sales`).
    - Joins `calendar.csv` (selecting state-specific `snap_CA` / `snap_TX` / `snap_WI` mapped to unified `snap` column!).
    - Joins `sell_prices.csv` on `(store_id, item_id, wm_yr_wk)`.
    - Produces **exact same columns & dtypes** as `synthetic.py`, with `is_regime_shift = 0` (or `1` on major holiday events if toggled — default `0` so real M5 stays neutral).
  - If CSV files are missing, raises a friendly `FileNotFoundError` printing exact Kaggle download filename instructions (`data/raw/m5/sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`).
- **Why this rocks:** Works identically on a tiny test fixture of fake M5-formatted CSVs inside `pytest`, proving real M5 compatibility with zero Kaggle dependency in CI!

---

### Task 5 — Comprehensive `pytest` Suite & Code Quality (`ruff`)
- **Files:**
  - `tests/test_schemas.py` — proves Pandera rejects negative sales, duplicate `(id, date)`, invalid `wday`/`snap`, and out-of-bounds `unit_cost > selling_price`.
  - `tests/test_synthetic.py` — determinism check (same seed → identical output), realistic traits check (zeros exist, regime shift increases mean/variance, schema passes).
  - `tests/test_m5_loader.py` — writes mini M5-format CSVs (`sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`) to `tmp_path`, runs `load_m5_sales(...)`, verifies **exact column & dtype parity** with synthetic Gold output and confirms `sample` filtering + state-specific SNAP mapping work!
  - `tests/test_storage_duckdb.py` — end-to-end Parquet + DuckDB round-trip check (`row_count`, SQL aggregation sanity).
- **Verify:**
  - `uv run ruff check src scripts tests`
  - `uv run pytest -v`

---

### Task 6 — Plain-English Concept Guide & 3-Question Walkthrough Quiz
- **Files:**
  - `docs/phase1_concepts.md`
- **Contents:**
  - Short, visual plain-English explanation of:
    1. Why **Polars** (`LazyFrame` + filter-before-unpivot) beats naive pandas on M5
    2. Why **Parquet + DuckDB** beats saving huge CSVs
    3. Why **Pandera** schema contracts save hours of silent ML bugs
    4. Why we built **synthetic-first** with injected regime shifts (previewing ACI in Phase 3!)
  - Clear explanation of every file created in Phase 1 ("which file does what").
  - **3-Question Self-Check Quiz** (interview/viva style) with hidden/collapsible answers.

---

## Verification Plan (Phase 1 Exit Criteria)
1. `uv run python --version` → `3.12.x`
2. `uv run python scripts/run_etl.py --source synthetic` → writes `data/gold/sales_daily.parquet`, `data/gold/items_dim.parquet`, and `data/gold/conformal_demand.duckdb` in `<5s` with zero errors.
3. DuckDB query confirms `sales_daily` and `items_dim` row counts match, zero nulls in required columns, `is_regime_shift` contains both `0` and `1`, and `zero_sales_pct > 0`.
4. `uv run ruff check src scripts tests` → 0 errors.
5. `uv run pytest -v` → 100% passing (including schema-parity test between `synthetic` and `m5`).
6. Atomic Git commit created for Phase 1.

---

## Self-Check Against `01-CONTEXT.md` & `REQUIREMENTS.md`
- Covers `REQ-DATA-01` (M5 loader with `sample` & `state` scope)? **Yes — Task 4**
- Covers `REQ-DATA-02` (synthetic generator with seasonality, zeros, regime shift)? **Yes — Task 3**
- Covers `REQ-DATA-03` (Polars Lazy ETL → Gold Parquet + DuckDB)? **Yes — Tasks 3 & 4**
- Covers `REQ-DATA-04` (Pandera validation failing loudly)? **Yes — Tasks 2 & 5**
- Honors locked `uv` + Python 3.12 wheel-safety decision? **Yes — Task 1**
- Honors locked learn-as-you-go doc + quiz preference? **Yes — Task 6**
- Avoids premature Phase 2+ features (lags, LightGBM, ACI, FastAPI)? **Yes**
