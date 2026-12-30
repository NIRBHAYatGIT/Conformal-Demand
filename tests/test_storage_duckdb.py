"""End-to-end tests for Gold Parquet writing and DuckDB materialization."""

from __future__ import annotations

from pathlib import Path

from conformal_demand.data import generate_synthetic_sales, query_summary, write_gold_outputs


def test_write_gold_outputs_round_trip(tmp_path: Path) -> None:
    sales_df = generate_synthetic_sales(
        seed=99,
        num_days=60,
        regime_shift_days=15,
        stores=[{"store_id": "CA_1", "state_id": "CA"}],
        departments=[{"dept_id": "FOODS_1", "cat_id": "FOODS"}],
        num_items_per_dept=4,
    )

    sales_parquet = tmp_path / "gold" / "sales_daily.parquet"
    items_parquet = tmp_path / "gold" / "items_dim.parquet"
    duckdb_path = tmp_path / "gold" / "conformal_demand.duckdb"

    validated_sales, items_dim = write_gold_outputs(
        sales_df, sales_parquet, items_parquet, duckdb_path
    )

    assert sales_parquet.exists()
    assert items_parquet.exists()
    assert duckdb_path.exists()
    assert validated_sales.height == 240
    assert items_dim.height == 4

    summary = query_summary(duckdb_path)
    assert summary["total_rows"] == 240
    assert summary["num_series"] == 4
    assert summary["items_dim_rows"] == 4
    assert summary["regime_shift_rows"] == 60
