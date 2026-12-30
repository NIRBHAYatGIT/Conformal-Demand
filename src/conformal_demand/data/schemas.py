"""Canonical Gold data contracts enforced with Pandera (Polars backend).

Both the synthetic demand generator and the real Walmart M5 loader MUST output
the exact same columns and data types defined here so downstream feature,
modeling, conformal, optimization, and API layers are 100% source-agnostic.
"""

from __future__ import annotations

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import Series

SALES_DAILY_COLUMNS: list[str] = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "date",
    "d_idx",
    "sales",
    "sell_price",
    "wday",
    "month",
    "year",
    "event_name_1",
    "event_type_1",
    "snap",
    "is_regime_shift",
]

ITEMS_DIM_COLUMNS: list[str] = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "mean_daily_sales",
    "zero_sales_pct",
    "avg_price",
    "unit_cost",
    "selling_price",
]


class SalesDailySchema(pa.DataFrameModel):
    """Schema contract for the Gold `sales_daily` fact table."""

    id: Series[pl.String] = pa.Field(nullable=False)
    item_id: Series[pl.String] = pa.Field(nullable=False)
    dept_id: Series[pl.String] = pa.Field(nullable=False)
    cat_id: Series[pl.String] = pa.Field(nullable=False)
    store_id: Series[pl.String] = pa.Field(nullable=False)
    state_id: Series[pl.String] = pa.Field(nullable=False)
    date: Series[pl.Date] = pa.Field(nullable=False)
    d_idx: Series[pl.Int32] = pa.Field(ge=1, nullable=False)
    sales: Series[pl.Float32] = pa.Field(ge=0.0, nullable=False)
    sell_price: Series[pl.Float32] = pa.Field(gt=0.0, nullable=True)
    wday: Series[pl.Int8] = pa.Field(ge=1, le=7, nullable=False)
    month: Series[pl.Int8] = pa.Field(ge=1, le=12, nullable=False)
    year: Series[pl.Int16] = pa.Field(ge=2000, le=2100, nullable=False)
    event_name_1: Series[pl.String] = pa.Field(nullable=True)
    event_type_1: Series[pl.String] = pa.Field(nullable=True)
    snap: Series[pl.Int8] = pa.Field(isin=[0, 1], nullable=False)
    is_regime_shift: Series[pl.Int8] = pa.Field(isin=[0, 1], nullable=False)

    class Config:
        strict = True
        coerce = False


class ItemsDimSchema(pa.DataFrameModel):
    """Schema contract for the Gold `items_dim` catalog lookup table."""

    id: Series[pl.String] = pa.Field(nullable=False, unique=True)
    item_id: Series[pl.String] = pa.Field(nullable=False)
    dept_id: Series[pl.String] = pa.Field(nullable=False)
    cat_id: Series[pl.String] = pa.Field(nullable=False)
    store_id: Series[pl.String] = pa.Field(nullable=False)
    state_id: Series[pl.String] = pa.Field(nullable=False)
    mean_daily_sales: Series[pl.Float32] = pa.Field(ge=0.0, nullable=False)
    zero_sales_pct: Series[pl.Float32] = pa.Field(ge=0.0, le=1.0, nullable=False)
    avg_price: Series[pl.Float32] = pa.Field(gt=0.0, nullable=False)
    unit_cost: Series[pl.Float32] = pa.Field(gt=0.0, nullable=False)
    selling_price: Series[pl.Float32] = pa.Field(gt=0.0, nullable=False)

    class Config:
        strict = True
        coerce = False


def validate_sales_daily(df: pl.DataFrame) -> pl.DataFrame:
    """Validate `sales_daily` schema, value bounds, and `(id, date)` uniqueness."""
    validated = SalesDailySchema.validate(df.select(SALES_DAILY_COLUMNS))

    # Composite primary-key check: one row per (series id, calendar date).
    n_unique = validated.select(["id", "date"]).n_unique()
    if n_unique != validated.height:
        n_dups = validated.height - n_unique
        raise ValueError(f"sales_daily contains {n_dups} duplicate (id, date) rows.")

    return validated


def validate_items_dim(df: pl.DataFrame) -> pl.DataFrame:
    """Validate `items_dim` schema, uniqueness, and cost <= selling_price rule."""
    validated = ItemsDimSchema.validate(df.select(ITEMS_DIM_COLUMNS))

    bad_margin = validated.filter(pl.col("unit_cost") > pl.col("selling_price")).height
    if bad_margin > 0:
        raise ValueError(f"items_dim contains {bad_margin} rows where unit_cost > selling_price.")

    return validated
