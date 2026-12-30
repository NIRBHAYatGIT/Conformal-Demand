# ConformalDemand

> **Probabilistic Supply-Chain Demand Forecasting & Inventory Optimizer**  
> LightGBM + Adaptive Conformal Inference (ACI) + Newsvendor Optimization + Polars + DuckDB + FastAPI

*Status: Phase 1 (Data Engineering & Validation Foundation) complete — see [`.planning/ROADMAP.md`](.planning/ROADMAP.md) for the full 7-phase build plan.*

## Quickstart (Phase 1)

```bash
# Install dependencies (pinned to Python 3.12 via uv)
uv sync

# Build validated Gold Parquet + DuckDB store using synthetic M5-shaped data
uv run python scripts/run_etl.py --source synthetic

# Or load real Walmart M5 CSVs (after placing them in data/raw/m5/)
uv run python scripts/run_etl.py --source m5 --scope sample --store CA_1
uv run python scripts/run_etl.py --source m5 --scope state --state CA

# Lint & run tests
uv run ruff check src scripts tests
uv run pytest -v
```

## Learn As You Go
- Phase 1 plain-English guide & viva quiz: [`docs/phase1_concepts.md`](docs/phase1_concepts.md)
