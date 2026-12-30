"""Tests for the synthetic M5-shaped retail demand generator."""

from __future__ import annotations

import polars as pl

from conformal_demand.data import SALES_DAILY_COLUMNS, generate_synthetic_sales


def test_synthetic_is_deterministic_with_same_seed() -> None:
    kwargs = {
        "seed": 123,
        "num_days": 60,
        "regime_shift_days": 15,
        "stores": [{"store_id": "CA_1", "state_id": "CA"}],
        "departments": [{"dept_id": "FOODS_1", "cat_id": "FOODS"}],
        "num_items_per_dept": 3,
    }
    df1 = generate_synthetic_sales(**kwargs)
    df2 = generate_synthetic_sales(**kwargs)
    assert df1.equals(df2)


def test_synthetic_exhibits_zeros_and_regime_shift_increase() -> None:
    df = generate_synthetic_sales(
        seed=42,
        num_days=240,
        regime_shift_days=60,
        stores=[{"store_id": "CA_1", "state_id": "CA"}],
        departments=[
            {"dept_id": "FOODS_1", "cat_id": "FOODS"},
            {"dept_id": "HOBBIES_1", "cat_id": "HOBBIES"},
        ],
        num_items_per_dept=10,
    )
    assert df.columns == SALES_DAILY_COLUMNS

    zero_rate = float((df["sales"] == 0.0).mean())
    assert 0.0 < zero_rate < 0.85

    calm = df.filter(pl.col("is_regime_shift") == 0)["sales"]
    shift = df.filter(pl.col("is_regime_shift") == 1)["sales"]
    assert shift.mean() > calm.mean()
    assert shift.std() > calm.std()
