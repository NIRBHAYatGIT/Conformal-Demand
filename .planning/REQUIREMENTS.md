# ConformalDemand — Requirements

## v1 Requirements (Must Ship for Resume, Defense & LinkedIn)

### Data Engineering & Quality (`REQ-DATA`)
- **REQ-DATA-01:** Automated ingestion script for **M5 Walmart** dataset (`sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`) supporting configurable scope (`sample`: 1 store / ~100–300 SKUs for fast dev & laptop runs; `state`: 1 full state / ~3,000 SKUs for thesis benchmark).
- **REQ-DATA-02:** Reproducible **synthetic retail generator** producing realistic seasonal, intermittent, price-sensitive, and regime-shifted sales so CI tests and anyone cloning the repo can run everything immediately without Kaggle credentials.
- **REQ-DATA-03:** **Polars Lazy ETL** transforming raw wide sales tables into normalized Bronze → Silver → Gold **Parquet** datasets loaded into **DuckDB** with zero OOM on 8–16 GB RAM.
- **REQ-DATA-04:** Automated **Pandera** data validation checks (no negative sales, valid dates, non-null prices where active, schema contracts).

### Feature Engineering & Validation (`REQ-FEAT`)
- **REQ-FEAT-01:** Zero-leakage feature module generating horizon-safe lags (`lag_28+` for direct/recursive 28-day forecasting), rolling stats (`mean`, `std`, `pct_zero` over 7/14/28/60 days), calendar/SNAP/event indicators, and price dynamics (price ratio to historical mean/max, price change momentum).
- **REQ-FEAT-02:** **Rolling-origin temporal cross-validation** splitter (at least 3 expanding windows of 28 days) with automated `pytest` assertions proving zero future-data leakage.

### Forecasting Models (`REQ-MOD`)
- **REQ-MOD-01:** Baseline models: Seasonal Naive (same day last week / 28 days ago) and Moving Average.
- **REQ-MOD-02:** Global **LightGBM** point forecaster (using Tweedie/Poisson or RMSE objective evaluated against zero-heavy sales) + **LightGBM Quantile Regression** models for `q = 0.05, 0.10, 0.50, 0.90, 0.95`.
- **REQ-MOD-03:** Full experiment tracking in **MLflow** logging parameters, WRMSSE / RMSE / MAE / Pinball Loss, runtime, feature importance, and versioned model artifacts.

### Conformal Prediction & ACI Engine (`REQ-CP`)
- **REQ-CP-01:** Clean, well-documented, unit-tested **Split Conformal Prediction** wrapper producing clipped non-negative prediction intervals (`max(0, lb)`).
- **REQ-CP-02:** Clean, hand-coded **Adaptive Conformal Inference (ACI)** engine implementing Gibbs & Candès update rule `α_{t+1} = clip(α_t + γ(α − err_t))` supporting configurable `α`, `γ`, and rolling calibration window size.
- **REQ-CP-03:** Multi-method evaluation suite comparing **(1) Gaussian**, **(2) Quantile Regression**, **(3) Split CP**, and **(4) ACI** across:
  - Empirical Coverage vs. Target Coverage (`80%`, `90%`, `95%`)
  - Mean Interval Width (sharpness) & Winkler / Interval Score
  - Coverage during **calm vs. regime-shift / holiday** periods
  - Sensitivity sweep over ACI learning rate `γ` (`0.005`, `0.01`, `0.05`, `0.10`).
- **REQ-CP-04:** Publication-ready benchmark charts (coverage-over-time plot, width-vs-coverage Pareto chart, gamma sensitivity curve) saved to `docs/figures/`.

### Supply-Chain Inventory Optimizer (`REQ-OPT`)
- **REQ-OPT-01:** **Newsvendor Critical Ratio** calculator (`CR = c_u / (c_u + c_o)`) converting underage/overage cost inputs into optimal service level.
- **REQ-OPT-02:** Order quantity, safety stock, and reorder point calculator consuming **empirical / conformal upper quantile** (not just naive Gaussian `Z * σ`) with configurable replenishment lead time `L`.
- **REQ-OPT-03:** Backtest cost simulator comparing total simulated dollar cost (`stockout_cost + holding_cost`) across all 4 uncertainty methods.

### Production API & MLOps (`REQ-API`, `REQ-OPS`)
- **REQ-API-01:** Modular **FastAPI** backend with Pydantic v2 schemas exposing:
  - `GET /health`
  - `GET /items` (searchable store/SKU catalog from DuckDB)
  - `POST /forecast` (point + conformal intervals + recommended order qty/ROP)
  - `POST /simulate/what-if` (price change, cost ratio, lead time, coverage level `α`)
  - `GET /monitoring/coverage` (rolling empirical coverage vs. target)
  - `GET /monitoring/drift` (latest Evidently drift summary)
- **REQ-API-02:** Strict input validation, structured logging, graceful error handling (unknown SKU returns `404`), and auto-generated OpenAPI docs.
- **REQ-OPS-01:** **Evidently AI** drift report generator comparing reference training window vs. simulated recent production window (price/demand covariate drift).
- **REQ-OPS-02:** **Docker + docker-compose.yml** spinning up FastAPI + MLflow + Demo UI with one command.
- **REQ-OPS-03:** **GitHub Actions CI** running `ruff` lint + `pytest` suite on every push.

### Interactive Demo & Portfolio Polish (`REQ-UI`, `REQ-DOC`)
- **REQ-UI-01:** Clean interactive dashboard displaying: SKU selector, interactive forecast + shaded conformal fan chart, live coverage-tracking chart, Newsvendor cost sliders (`c_u`, `c_o`, lead time), and side-by-side method comparison table.
- **REQ-DOC-01:** Case-study `README.md` with architecture diagram, problem framing, benchmark table & charts, engineering post-mortem ("what failed & trade-offs"), quickstart instructions, and demo GIF/screenshots.

---

## v2 Stretch Requirements (After v1 Ships & Benchmarks Pass)
- **REQ-V2-01:** **AgACI** (Aggregated ACI) combining multiple `γ` experts online so you don't have to hand-tune `γ`.
- **REQ-V2-02:** **Bottom-up / MinT Hierarchical Reconciliation** ensuring SKU forecasts sum cleanly to Store/Department/State totals.
- **REQ-V2-03:** **Signed / Asymmetric Conformal Scores** (Conformalized Quantile Regression — **CQR**) for heteroscedastic demand (wider bands on high-volume/volatile items!).
- **REQ-V2-04:** **LangGraph Planning Copilot** backed by read-only DuckDB + optimizer tools so planners can ask *"Which CA stores risk stockouts next week if price rises 5%?"*
- **REQ-V2-05:** Live cloud deployment (Render/Railway/HF Spaces) + 4-part LinkedIn launch post drafts.

---

## Out of Scope
- Real-time Kafka/Redpanda ingestion (belongs in FraudOps; batch + simulated rolling daily replay fits retail supply chains better).
- Deep learning transformers (TFT/DeepAR) unless added purely as a post-v1 appendix comparison.
- Authentication / multi-tenant billing.
