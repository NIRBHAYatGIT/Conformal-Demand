"""Tests for the Polars LazyFrame Walmart M5 CSV loader and schema parity."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from conformal_demand.data import generate_synthetic_sales, load_m5_sales, validate_sales_daily


def _write_mini_m5_fixture(m5_dir: Path) -> None:
    """Create tiny M5-formatted CSV files covering CA and TX stores."""
    sales = pl.DataFrame(
        {
            "id": ["FOODS_1_001_CA_1", "FOODS_1_002_CA_1", "FOODS_1_001_TX_1"],
            "item_id": ["FOODS_1_001", "FOODS_1_002", "FOODS_1_001"],
            "dept_id": ["FOODS_1", "FOODS_1", "FOODS_1"],
            "cat_id": ["FOODS", "FOODS", "FOODS"],
            "store_id": ["CA_1", "CA_1", "TX_1"],
            "state_id": ["CA", "CA", "TX"],
            "d_1": [4, 0, 2],
            "d_2": [7, 1, 5],
            "d_3": [3, 0, 6],
        }
    )
    calendar = pl.DataFrame(
        {
            "date": ["2011-01-29", "2011-01-30", "2011-01-31"],
            "wm_yr_wk": [11101, 11101, 11101],
            "wday": [1, 2, 3],
            "month": [1, 1, 1],
            "year": [2011, 2011, 2011],
            "d": ["d_1", "d_2", "d_3"],
            "event_name_1": [None, "SuperBowl", None],
            "event_type_1": [None, "Sporting", None],
            "snap_CA": [1, 0, 1],
            "snap_TX": [0, 1, 0],
            "snap_WI": [0, 0, 0],
        }
    )
    prices = pl.DataFrame(
        {
            "store_id": ["CA_1", "CA_1", "TX_1"],
            "item_id": ["FOODS_1_001", "FOODS_1_002", "FOODS_1_001"],
            "wm_yr_wk": [11101, 11101, 11101],
            "sell_price": [2.50, 4.75, 2.60],
        }
    )

    m5_dir.mkdir(parents=True, exist_ok=True)
    sales.write_csv(m5_dir / "sales_train_evaluation.csv")
    calendar.write_csv(m5_dir / "calendar.csv")
    prices.write_csv(m5_dir / "sell_prices.csv")


def test_m5_loader_matches_synthetic_gold_schema(tmp_path: Path) -> None:
    _write_mini_m5_fixture(tmp_path)

    m5_df = load_m5_sales(tmp_path, scope="sample", store_id="CA_1", sample_max_items=1)
    syn_df = generate_synthetic_sales(
        seed=1,
        num_days=30,
        regime_shift_days=5,
        stores=[{"store_id": "CA_1", "state_id": "CA"}],
        departments=[{"dept_id": "FOODS_1", "cat_id": "FOODS"}],
        num_items_per_dept=1,
    )

    # Exact column and dtype parity across synthetic and real M5 paths!
    assert m5_df.schema == syn_df.schema
    validate_sales_daily(m5_df)

    # sample_max_items=1 keeps only 1 series * 3 days = 3 rows.
    assert m5_df.height == 3
    assert m5_df["id"].unique().to_list() == ["FOODS_1_001_CA_1"]
    assert m5_df["snap"].to_list() == [1, 0, 1]


def test_m5_loader_state_scope_maps_tx_snap(tmp_path: Path) -> None:
    _write_mini_m5_fixture(tmp_path)

    tx_df = load_m5_sales(tmp_path, scope="state", state_id="TX")
    assert tx_df.height == 3
    assert tx_df["state_id"].unique().to_list() == ["TX"]
    assert tx_df["snap"].to_list() == [0, 1, 0]


def test_m5_loader_missing_files_raises_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="m5-forecasting-accuracy"):
        load_m5_sales(tmp_path)
