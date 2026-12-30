# ConformalDemand — Probabilistic Supply-Chain Demand Forecasting & Inventory Optimizer

## 1. Vision & Core Problem
Retailers lose billions every year from two opposite mistakes: **stockouts** (empty shelves, lost sales) and **overstock** (expired goods, warehouse cost). Most student and industry ML projects output a single **point forecast** (e.g., *"Tomorrow Store 3 will sell 42 units"*), which hides uncertainty and forces warehouse planners to guess safety stock.

**ConformalDemand** turns raw historical retail sales into **economically optimal, distribution-free stocking decisions**:
1. Predict expected daily demand using a global **LightGBM** model over **Polars + DuckDB** feature pipelines.
2. Wrap predictions with **Adaptive Conformal Inference (ACI)** (Gibbs & Candès) so intervals stay **guaranteed near target coverage (e.g., 90%)** even when real-world shopping patterns shift — without assuming bell-curve errors.
3. Translate intervals directly into **reorder points, safety stock, and dollar cost trade-offs** using **Newsvendor optimization**.
4. Serve predictions, coverage health, and what-if simulations through a production-grade **FastAPI** service with **MLflow**, **Evidently AI** drift monitoring, **Docker Compose**, and **pytest** CI/CD.
5. *(v2 Stretch)* Add a **DuckDB-grounded LLM Planning Copilot** so non-technical planners can ask natural-language stockout and pricing questions without hallucinated numbers.

## 2. Target Audience & Career Goal
- **Academic:** Master's final-year capstone / thesis with a clean, reproducible empirical study and ablation table.
- **Career:** Resume & LinkedIn showcase targeting **Data Scientist, ML Engineer, Applied Scientist, and AI/Data Engineer** roles.
- **Hardware Constraint:** Designed to run cleanly on a **standard laptop CPU** (no GPU required) using Polars lazy evaluation, DuckDB columnar storage, and smart M5 subsetting for rapid iteration before scaling up.

## 3. Master's Thesis Hypothesis (What Makes It Publishable / Defensible)
> **Hypothesis:** On non-stationary hierarchical retail demand (M5 Walmart dataset), **Adaptive Conformal Inference (ACI)** wrapped around a global **LightGBM** forecaster achieves empirical coverage closer to target `1 − α` than Gaussian normal intervals, LightGBM Quantile Regression, and static Split Conformal Prediction — producing **lower simulated Newsvendor inventory cost** during holiday and price-shift regimes.

**4-Method Benchmark Ablation:**
| Method | Assumptions | Handles Regime Shift? | Expected Limitation |
| :--- | :--- | :--- | :--- |
| **1. Gaussian Interval (Baseline)** | Normal, symmetric errors | No | Fails on skewed, zero-heavy retail sales |
| **2. LightGBM Quantile Regression** | Parametric pinball loss | Partially | Poor finite-sample coverage under shift |
| **3. Split Conformal Prediction** | Exchangeability (i.i.d.) | No | Coverage drops during holidays/promotions |
| **4. Adaptive Conformal Inference (ACI)** | Distribution-free, online feedback | **Yes** | Slight interval jitter if learning rate `γ` is too high (test `γ` sensitivity + **AgACI** stretch) |

## 4. Architecture

```mermaid
flowchart LR
    Raw["M5 Walmart CSVs (sales, calendar, prices)"] --> ETL["Polars Lazy ETL -> Parquet (Bronze/Silver/Gold)"]
    ETL --> DB["DuckDB Analytics Store"]
    DB --> FE["Zero-Leakage Time-Series Features"]
    FE --> LGBM["Global LightGBM + Baselines (MLflow Tracked)"]
    LGBM --> CP["Uncertainty Engine: Gaussian / Quantile / Split CP / ACI"]
    CP --> OPT["Newsvendor Inventory Optimizer (Safety Stock, ROP, Cost)"]
    OPT --> API["FastAPI + Pydantic v2 (Forecast / What-If / Drift Endpoints)"]
    DB --> MON["Evidently AI Drift + Coverage Monitor"]
    MON --> API
    API --> UI["Interactive Dashboard (Streamlit or Next.js)"]
    API -.-> LLM["v2 Stretch: LangGraph Planning Copilot (DuckDB Tools)"]
```

## 5. Clean Production Repository Layout
```text
conformal-demand/
├── .planning/                  # GSD planning, research, requirements, roadmap, state
├── configs/                    # YAML configs (features, hyperparams, ACI alpha/gamma, costs)
├── data/                       # gitignored raw/interim/gold Parquet + DuckDB file
├── src/
│   └── conformal_demand/
│       ├── data/               # Polars ingestion, cleaning, DuckDB writer, Pandera checks
│       ├── features/           # Zero-leakage lags, rolling windows, calendar/SNAP/price ratios
│       ├── models/             # Seasonal Naive, LightGBM point & quantile, MLflow logging
│       ├── conformal/          # Split CP, ACI (Gibbs & Candès), AgACI (pure ~30-line core!)
│       ├── optimization/       # Newsvendor critical ratio, safety stock, ROP, cost simulator
│       ├── monitoring/         # Empirical coverage tracker + Evidently AI drift reports
│       ├── api/                # FastAPI routers, Pydantic v2 schemas, dependencies, health
│       └── copilot/            # (v2) Tool-calling planner agent backed by DuckDB + optimizer
├── scripts/                    # CLI entry points (download, etl, train, benchmark, replay)
├── ui/                         # Lightweight interactive demo dashboard
├── tests/                      # pytest unit tests (zero-leakage tests, ACI math, API tests)
├── docs/                       # Architecture diagrams, thesis tables, README case-study assets
├── Dockerfile
├── docker-compose.yml          # FastAPI + MLflow + UI
└── .github/workflows/ci.yml    # ruff + pytest CI pipeline
```

## 6. Learn-As-You-Go Philosophy (No Prior Expertise Assumed)
Every phase starts with a plain-English concept brief before code is written:
- **Use battle-tested libraries** for infrastructure (`polars`, `duckdb`, `lightgbm`, `fastapi`, `pydantic`, `mlflow`, `evidently`).
- **Hand-code & deeply understand the ~30-line core algorithms**: zero-leakage lag shifting, the **ACI update formula** (`α_{t+1} = α_t + γ(α − err_t)`), and the **Newsvendor Critical Ratio** (`CR = c_u / (c_u + c_o)`).
- Every phase outputs **real metrics + charts** you can cite directly in your thesis defense and LinkedIn posts.

## 7. Explicit Non-Goals (Scope Discipline)
- No distributed Spark/Kubernetes cluster (single-node Polars + DuckDB is faster and cleaner on M5).
- No deep-learning-first sprawl (keep focus on LightGBM + conformal statistics; optional neural comparison only after v1 ships).
- No LLM wrapping without deterministic data grounding (if v2 copilot is built, every number comes from DuckDB/optimizer tools).
- No random `train_test_split` anywhere in the codebase — strictly enforced via automated tests.

## 8. Tech Stack
- **Language & Packaging:** Python 3.11+, `uv` (fast dependency management), `ruff`
- **Data Engineering:** `polars`, `duckdb`, `pyarrow`, `pandera`
- **ML & Statistics:** `lightgbm`, `scikit-learn`, `scipy`, `numpy`, custom `SplitCP` & `ACI` (cross-checked mathematically)
- **MLOps & Monitoring:** `mlflow`, `evidently`
- **API & Validation:** `fastapi`, `uvicorn`, `pydantic` v2, `httpx`
- **Demo UI:** `streamlit` (fastest live interactive charts + HF Spaces/Render friendly) or Next.js (optional)
- **Quality & Infra:** `pytest`, `Docker`, `docker-compose`, GitHub Actions
