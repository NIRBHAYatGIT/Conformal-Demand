"""Gold Parquet & DuckDB storage writer + catalog builder + summary queries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from conformal_demand.data.schemas import (
    ITEMS_DIM_COLUMNS,
    validate_items_dim,
    validate_sales_daily,
)

# Typical retail gross margins by category (used to synthesize unit_cost when
# raw M5 datasets do not disclose wholesale procurement cost).
_CATEGORY_MARGIN: dict[str, float] = {
    "FOODS": 0.28,
    "HOUSEHOLD": 0.35,
    "HOBBIES": 0.42,
}


def build_items_dim(sales_daily: pl.DataFrame) -> pl.DataFrame:
    """Aggregate SKU-level summary stats and economics from `sales_daily`."""
    margin_expr = (
        pl.when(pl.col("cat_id") == "FOODS")
        .then(_CATEGORY_MARGIN["FOODS"])
        .when(pl.col("cat_id") == "HOUSEHOLD")
        .then(_CATEGORY_MARGIN["HOUSEHOLD"])
        .when(pl.col("cat_id") == "HOBBIES")
        .then(_CATEGORY_MARGIN["HOBBIES"])
        .otherwise(0.32)
    )

    items = (
        sales_daily.group_by(["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"])
        .agg(
            pl.col("sales").mean().cast(pl.Float32).alias("mean_daily_sales"),
            (pl.col("sales") == 0.0).mean().cast(pl.Float32).alias("zero_sales_pct"),
            pl.col("sell_price").mean().fill_null(1.0).cast(pl.Float32).alias("avg_price"),
        )
        .with_columns(
            pl.col("avg_price").alias("selling_price"),
            (pl.col("avg_price") * (1.0 - margin_expr))
            .round(2)
            .cast(pl.Float32)
            .alias("unit_cost"),
        )
        .with_columns(
            # Guard against extreme low prices rounding unit_cost to 0.00.
            pl.when(pl.col("unit_cost") <= 0.0)
            .then(pl.col("selling_price") * 0.5)
            .otherwise(pl.col("unit_cost"))
            .cast(pl.Float32)
            .alias("unit_cost")
        )
        .select(ITEMS_DIM_COLUMNS)
        .sort("id")
    )
    return items


def write_gold_outputs(
    sales_daily: pl.DataFrame,
    sales_parquet_path: str | Path,
    items_parquet_path: str | Path,
    duckdb_path: str | Path,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Validate Gold tables, write Parquet files, and materialize DuckDB tables."""
    validated_sales = validate_sales_daily(sales_daily)
    items_dim = validate_items_dim(build_items_dim(validated_sales))

    sales_path = Path(sales_parquet_path)
    items_path = Path(items_parquet_path)
    db_path = Path(duckdb_path)

    sales_path.parent.mkdir(parents=True, exist_ok=True)
    items_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    validated_sales.write_parquet(sales_path)
    items_dim.write_parquet(items_path)

    # Load validated Parquet into DuckDB so FastAPI / SQL analytics can query instantly.
    sales_sql_path = sales_path.resolve().as_posix().replace("'", "''")
    items_sql_path = items_path.resolve().as_posix().replace("'", "''")

    with duckdb.connect(str(db_path)) as con:
        con.execute(
            f"CREATE OR REPLACE TABLE sales_daily AS SELECT * FROM read_parquet('{sales_sql_path}')"
        )
        con.execute(
            f"CREATE OR REPLACE TABLE items_dim AS SELECT * FROM read_parquet('{items_sql_path}')"
        )

    return validated_sales, items_dim


def query_summary(duckdb_path: str | Path) -> dict[str, Any]:
    """Return high-level sanity metrics from the materialized DuckDB store."""
    with duckdb.connect(str(duckdb_path), read_only=True) as con:
        row = con.execute(
            """
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT id) AS num_series,
                MIN(date) AS min_date,
                MAX(date) AS max_date,
                ROUND(AVG(sales), 3) AS mean_sales,
                ROUND(AVG(CASE WHEN sales = 0 THEN 1.0 ELSE 0.0 END) * 100, 2) AS zero_sales_pct,
                SUM(is_regime_shift) AS regime_shift_rows
            FROM sales_daily
            """
        ).fetchone()
        n_items = con.execute("SELECT COUNT(*) FROM items_dim").fetchone()[0]

    assert row is not None
    return {
        "total_rows": int(row[0]),
        "num_series": int(row[1]),
        "items_dim_rows": int(n_items),
        "min_date": str(row[2]),
        "max_date": str(row[3]),
        "mean_sales": float(row[4]),
        "zero_sales_pct": float(row[5]),
        "regime_shift_rows": int(row[6]),
    }
