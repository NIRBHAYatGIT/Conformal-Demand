# ConformalDemand — Project State

- **Current Stage:** Phase 1 COMPLETE & verified ✅
- **Active Workspace:** `C:\Users\Nirbhay Lamba\.gemini\antigravity\scratch\conformal-demand`
- **Next Phase:** Phase 2 — Zero-Leakage Features, Baselines & Global LightGBM + MLflow
- **Recommended Next Step:** Run `/gsd-discuss-phase 2` or `/gsd-plan-phase 2` to continue.

## Decisions Locked
- **Project:** ConformalDemand (Probabilistic Demand Forecasting & Inventory Optimizer)
- **Core Stack:** Python 3.12 (`uv`), Polars 2.2, DuckDB 2.0, Pandera 0.37, LightGBM (Phase 2), Custom Split CP + ACI (Phase 3), SciPy/Newsvendor (Phase 4), MLflow, Evidently AI, FastAPI + Pydantic v2, Streamlit UI, Docker Compose, GitHub Actions.
- **Compute Target:** Standard laptop CPU (no GPU required).
- **Learning Mode:** Plain-English concept doc per phase + clearly commented core logic + 3-question walkthrough quiz.
- **Phase 1 Context (`01-CONTEXT.md`):**
  - Data strategy: **Synthetic-first** with identical Gold schema + pluggable real **M5 Walmart CSV loader**.
  - M5 default scope: **`sample`** (1 store, ~300 SKUs) for dev + **`state`** (~3,000 SKUs) for thesis benchmarks.
  - Tooling: **`uv`** + `pyproject.toml` + `uv.lock` + `ruff`.

## Completed Phases
- **Phase 1:** Foundation, Data Pipeline & Zero-Leakage DuckDB Store (`01-SUMMARY.md`) — 12/12 tests passing, ruff clean, 64,800 rows built in 0.63s.

## Completed Artifacts
- `.planning/research/DOMAIN_RESEARCH.md`
- `.planning/PROJECT.md`
- `.planning/config.json`
- `.planning/REQUIREMENTS.md`
- `.planning/ROADMAP.md`
- `.planning/STATE.md`
- `.planning/phases/01-foundation-data-pipeline/01-CONTEXT.md`
- `.planning/phases/01-foundation-data-pipeline/01-PLAN.md`
- `.planning/phases/01-foundation-data-pipeline/01-SUMMARY.md`
- `docs/phase1_concepts.md`
