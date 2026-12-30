# ConformalDemand — Build Roadmap

> **Estimated Pace:** ~8–12 weeks part-time (or faster with focused sprints).  
> **Rule:** Every phase delivers a **working, tested artifact** + a **plain-English concept guide** so you learn and own the architecture as you build.

---

## Phase 1: Foundation, Data Pipeline & Zero-Leakage DuckDB Store
**Goal:** One command generates clean, validated Gold Parquet data + DuckDB database (works with BOTH synthetic demo data and real M5 Walmart data).
- **Covers:** `REQ-DATA-01..04`
- **Deliverables:**
  - `pyproject.toml` (`uv`), `src/conformal_demand/` package layout, `ruff` + `pytest` setup
  - Synthetic retail demand generator (with seasonality + injected regime shifts for testing!)
  - M5 loader + Polars Lazy Bronze → Silver → Gold ETL → DuckDB
  - Pandera validation checks + unit tests
- **What You'll Learn:** Why Polars/DuckDB beat pandas on millions of rows, Parquet columnar storage, and why M5 is shaped the way it is.

## Phase 2: Zero-Leakage Features, Baselines & Global LightGBM + MLflow
**Goal:** Train reproducible point & quantile forecasting models tracked in MLflow, beating naive baselines with mathematically verified zero leakage.
- **Covers:** `REQ-FEAT-01..02`, `REQ-MOD-01..03`
- **Deliverables:**
  - Horizon-safe lag/rolling/price/SNAP feature pipeline + strict leakage tests
  - 3-window rolling-origin temporal CV splitter
  - Seasonal Naive, LightGBM Point (Tweedie/RMSE), and LightGBM Quantile models logged to MLflow
  - Baseline evaluation report (RMSE, MAE, WRMSSE proxy, Pinball Loss)
- **What You'll Learn:** Why random shuffling ruins time-series ML, how global tree models learn across thousands of products, and how MLflow tracks experiments.

## Phase 3: Uncertainty Engine — Split Conformal & Adaptive Conformal Inference (ACI)
**Goal:** Hand-code the core research innovation (~30 lines of crystal-clear math), run the 4-method benchmark ablation, and generate thesis-grade charts.
- **Covers:** `REQ-CP-01..04`
- **Deliverables:**
  - Pure, unit-tested `SplitConformal` and `AdaptiveConformalInference` modules
  - Automated benchmark runner comparing **Gaussian vs. Quantile LightGBM vs. Split CP vs. ACI**
  - Regime-shift evaluation (calm weeks vs. holiday/volatility spike) + `γ` sensitivity sweep
  - Publication-ready charts saved to `docs/figures/`
- **What You'll Learn:** Conformal prediction intuition, why ACI beats normal bell curves when demand shifts, and how to read a coverage-vs-width trade-off chart.

## Phase 4: Newsvendor Inventory Optimizer & Dollar-Cost Backtest
**Goal:** Turn statistical intervals into real business decisions — safety stock, reorder points, and simulated profit/cost savings.
- **Covers:** `REQ-OPT-01..03`
- **Deliverables:**
  - Newsvendor Critical Ratio calculator + lead-time ROP/safety stock module
  - Rolling backtest simulator proving which uncertainty method minimizes `stockout_cost + holding_cost`
  - Unit tests verifying cost math and edge cases (zero demand, extreme cost ratios)
- **What You'll Learn:** How Data Scientists translate ML metrics (`MAE`, `90% coverage`) into executive language (`$ saved`, `stockout rate`).

## Phase 5: Production FastAPI Service & Evidently Drift Monitoring
**Goal:** Package the entire forecasting + conformal + optimization pipeline as a clean, async, documented REST API with automated drift checks.
- **Covers:** `REQ-API-01..02`, `REQ-OPS-01`
- **Deliverables:**
  - FastAPI app with dependency-injected DuckDB store & MLflow/local artifact loader
  - Endpoints: `/health`, `/items`, `/forecast`, `/simulate/what-if`, `/monitoring/coverage`, `/monitoring/drift`
  - Evidently AI covariate/target drift report worker
  - `pytest` API integration tests via `httpx.AsyncClient` / `TestClient`
- **What You'll Learn:** Clean FastAPI architecture, Pydantic v2 validation, HTTP error handling, and production drift monitoring.

## Phase 6: Interactive Demo UI, Docker Compose & CI/CD
**Goal:** Make the project effortlessly runnable and visually compelling in under 10 seconds for recruiters and thesis reviewers.
- **Covers:** `REQ-OPS-02..03`, `REQ-UI-01`
- **Deliverables:**
  - Interactive dashboard (shaded conformal fan chart, live coverage gauge, cost sliders, method comparison tab)
  - `Dockerfile` + `docker-compose.yml` (API + MLflow + UI)
  - GitHub Actions CI (`ruff` + `pytest`)
- **What You'll Learn:** Containerization, reproducible environments, and automated quality gates.

## Phase 7: Case-Study README, Thesis Write-Up Assets & v2 Stretch
**Goal:** Polish for maximum hiring-manager conversion, thesis defense readiness, and LinkedIn launch.
- **Covers:** `REQ-DOC-01` (+ optional `REQ-V2-01..05`)
- **Deliverables:**
  - Engineering case-study `README.md` (architecture, benchmark results, post-mortem, GIF)
  - Optional v2 upgrades: **CQR**, **AgACI**, **hierarchical reconciliation**, and **DuckDB-grounded LangGraph Planning Copilot**
  - Cloud deployment guide + LinkedIn launch post series
- **What You'll Learn:** How to present technical trade-offs like a senior engineer.
