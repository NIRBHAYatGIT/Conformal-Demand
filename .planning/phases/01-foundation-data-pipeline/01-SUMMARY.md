# Phase 1 Summary — Foundation, Data Pipeline & Zero-Leakage DuckDB Store

- **Status:** Complete & Verified ✅
- **Completed:** 2026-12-30
- **Requirements Met:** `REQ-DATA-01`, `REQ-DATA-02`, `REQ-DATA-03`, `REQ-DATA-04`

## What Was Built
1. **Modern Python 3.12 Project Scaffold (`uv`):**
   - `pyproject.toml`, `.python-version` (`3.12`), `uv.lock`, `.gitignore`, `configs/data_config.yaml`, `README.md`
   - Pinned to Python 3.12 to avoid wheel lag on Python 3.14 for `lightgbm`, `mlflow`, and `evidently`.
2. **Pandera Gold Contracts (`src/conformal_demand/data/schemas.py`):**
   - `SalesDailySchema` (strict columns/dtypes, bounds, composite `(id, date)` uniqueness check).
   - `ItemsDimSchema` (unique `id`, positive prices/costs, `unit_cost <= selling_price`).
3. **Synthetic M5-Shaped Generator (`src/conformal_demand/data/synthetic.py`):**
   - Realistic retail demand (intermittent zeros, weekend/SNAP/holiday lift, price elasticity, Gamma-Poisson overdispersion).
   - Injects a **90-day regime shift** (mean shift + volatility spike, flagged `is_regime_shift = 1`) for Phase 3 ACI testing.
4. **Pluggable Real Walmart M5 Loader (`src/conformal_demand/data/m5_loader.py`):**
   - Polars `LazyFrame` pipeline filtering *before* unpivoting (`sample` or `state` scope), mapping state-specific `snap_*` columns.
   - Proven exact schema & dtype parity with synthetic output.
5. **Storage & CLI (`storage.py`, `scripts/run_etl.py`):**
   - Validates data, builds `items_dim`, writes compressed Gold Parquet, and loads DuckDB.
6. **Learn-As-You-Go Guide (`docs/phase1_concepts.md`):**
   - Plain-English explanation of Polars, DuckDB, Parquet, Pandera, synthetic regime shifts, and a 3-question viva quiz.

## Verification Results
- `scripts/run_etl.py --source synthetic` → **0.63s**, `64,800` rows (`120` series × `540` days), `26.36%` zero-sales days, `10,800` regime-shift rows, `120` `items_dim` rows.
- `ruff check src scripts tests` → **All checks passed (0 errors)**.
- `pytest -v` → **12 passed in 1.79s** (including synthetic/M5 schema parity & corrupted-data rejection).

## Deviation / Bug Fixes Caught During Execution
- `README.md` needed to exist for `hatchling` editable build → created starter `README.md`.
- `pandera 0.37.1` imports `Series` from `pandera.typing.polars` (not `pandera.typing`) → updated `schemas.py`.
- Wrapped 14 lines > 100 chars for `ruff` compliance.

## Next Step
- Run `/gsd-discuss-phase 2` (or `/gsd-plan-phase 2`) to build **Phase 2: Zero-Leakage Features, Baselines & Global LightGBM + MLflow**.
