"""Tests for Pandera Gold schema contracts and rejection of corrupted data."""

from __future__ import annotations

import pandera.errors as pa_errors
import polars as pl
import pytest

from conformal_demand.data import (
    build_items_dim,
    generate_synthetic_sales,
    validate_items_dim,
    validate_sales_daily,
)


def _tiny_sales() -> pl.DataFrame:
    return generate_synthetic_sales(
        seed=7,
        num_days=45,
        regime_shift_days=10,
        stores=[{"store_id": "CA_1", "state_id": "CA"}],
        departments=[{"dept_id": "FOODS_1", "cat_id": "FOODS"}],
        num_items_per_dept=2,
    )


def test_validate_sales_daily_accepts_clean_data() -> None:
    df = _tiny_sales()
    validated = validate_sales_daily(df)
    assert validated.height == df.height


def test_validate_sales_daily_rejects_negative_sales() -> None:
    df = _tiny_sales().with_columns(
        pl.when(pl.col("d_idx") == 1)
        .then(-3.0)
        .otherwise(pl.col("sales"))
        .cast(pl.Float32)
        .alias("sales")
    )
    with pytest.raises(pa_errors.SchemaError):
        validate_sales_daily(df)


def test_validate_sales_daily_rejects_invalid_wday() -> None:
    df = _tiny_sales().with_columns(pl.lit(9, dtype=pl.Int8).alias("wday"))
    with pytest.raises(pa_errors.SchemaError):
        validate_sales_daily(df)


def test_validate_sales_daily_rejects_invalid_snap() -> None:
    df = _tiny_sales().with_columns(pl.lit(2, dtype=pl.Int8).alias("snap"))
    with pytest.raises(pa_errors.SchemaError):
        validate_sales_daily(df)


def test_validate_sales_daily_rejects_duplicate_id_date() -> None:
    df = _tiny_sales()
    dup_df = pl.concat([df, df.head(1)], how="vertical")
    with pytest.raises(ValueError, match="duplicate"):
        validate_sales_daily(dup_df)


def test_validate_items_dim_rejects_cost_above_price() -> None:
    items = build_items_dim(_tiny_sales()).with_columns(
        (pl.col("selling_price") + 5.0).cast(pl.Float32).alias("unit_cost")
    )
    with pytest.raises(ValueError, match="unit_cost > selling_price"):
        validate_items_dim(items)
