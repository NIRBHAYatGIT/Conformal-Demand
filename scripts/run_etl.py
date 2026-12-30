"""CLI entry point for Phase 1 ETL: build Gold Parquet + DuckDB store.

Examples:
    uv run python scripts/run_etl.py --source synthetic
    uv run python scripts/run_etl.py --source m5 --scope sample --store CA_1
    uv run python scripts/run_etl.py --source m5 --scope state --state CA
"""

from __future__ import annotations

import argparse
import time

from conformal_demand.config import DEFAULT_DATA_CONFIG_PATH, load_yaml_config, resolve_project_path
from conformal_demand.data import (
    generate_synthetic_from_config,
    load_m5_sales,
    query_summary,
    write_gold_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build ConformalDemand Gold Parquet + DuckDB data."
    )
    parser.add_argument(
        "--source",
        choices=["synthetic", "m5"],
        default="synthetic",
        help="Data source to ingest (default: synthetic).",
    )
    parser.add_argument(
        "--scope",
        choices=["sample", "state"],
        default=None,
        help="M5 subsetting scope ('sample' or 'state'). Ignored for synthetic.",
    )
    parser.add_argument("--state", default=None, help="M5 state_id (CA, TX, WI).")
    parser.add_argument("--store", default=None, help="M5 store_id for sample scope (e.g., CA_1).")
    parser.add_argument(
        "--m5-dir", default=None, help="Directory holding raw Walmart M5 CSV files."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_DATA_CONFIG_PATH),
        help="Path to YAML data configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    paths = cfg["paths"]

    sales_parquet = resolve_project_path(paths["sales_parquet"])
    items_parquet = resolve_project_path(paths["items_parquet"])
    duckdb_path = resolve_project_path(paths["duckdb_path"])

    t0 = time.perf_counter()

    if args.source == "synthetic":
        print("[ETL] Generating synthetic M5-shaped retail demand dataset...")
        sales_df = generate_synthetic_from_config(cfg)
    else:
        m5_cfg = cfg["m5"]
        m5_dir = resolve_project_path(args.m5_dir or paths["raw_m5_dir"])
        scope = args.scope or m5_cfg["default_scope"]
        state_id = args.state or m5_cfg["default_state"]
        store_id = args.store or m5_cfg["default_store"]
        print(
            f"[ETL] Loading Walmart M5 dataset "
            f"(scope={scope}, state={state_id}, store={store_id})..."
        )
        sales_df = load_m5_sales(
            m5_dir=m5_dir,
            scope=scope,
            state_id=state_id,
            store_id=store_id,
            sample_max_items=int(m5_cfg["sample_max_items"]),
            prefer_evaluation=bool(m5_cfg["use_evaluation_file"]),
        )

    print("[ETL] Validating Pandera contracts and writing Gold Parquet + DuckDB...")
    write_gold_outputs(
        sales_daily=sales_df,
        sales_parquet_path=sales_parquet,
        items_parquet_path=items_parquet,
        duckdb_path=duckdb_path,
    )

    summary = query_summary(duckdb_path)
    elapsed = time.perf_counter() - t0

    print(f"[ETL] Done in {elapsed:.2f}s")
    print(f"  sales_daily.parquet : {sales_parquet}")
    print(f"  items_dim.parquet   : {items_parquet}")
    print(f"  duckdb              : {duckdb_path}")
    print(f"  rows                : {summary['total_rows']:,} ({summary['num_series']} series)")
    print(f"  items_dim rows      : {summary['items_dim_rows']:,}")
    print(f"  date range          : {summary['min_date']} -> {summary['max_date']}")
    print(f"  mean sales          : {summary['mean_sales']}")
    print(f"  zero-sales days (%) : {summary['zero_sales_pct']}%")
    print(f"  regime-shift rows   : {summary['regime_shift_rows']:,}")


if __name__ == "__main__":
    main()
