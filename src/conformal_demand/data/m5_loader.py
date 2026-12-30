"""Memory-safe Polars LazyFrame ETL loader for the real Walmart M5 dataset.

Expected files inside `m5_dir` (downloaded from Kaggle M5 Forecasting Accuracy):
- `sales_train_evaluation.csv` (preferred) or `sales_train_validation.csv`
- `calendar.csv`
- `sell_prices.csv`

Key performance insight:
We ALWAYS filter rows (by `state_id` or `store_id` + `sample_max_items`) BEFORE
unpivoting `d_1..d_1941` from wide to long format. Filtering first keeps memory
usage tiny on a standard laptop CPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import polars as pl

from conformal_demand.data.schemas import SALES_DAILY_COLUMNS

M5Scope = Literal["sample", "state"]

_SNAP_BY_STATE = {
    "CA": "snap_CA",
    "TX": "snap_TX",
    "WI": "snap_WI",
}


def _resolve_m5_files(m5_dir: Path, prefer_evaluation: bool = True) -> tuple[Path, Path, Path]:
    """Locate required M5 CSV files or raise a helpful download message."""
    if prefer_evaluation:
        sales_candidates = [
            m5_dir / "sales_train_evaluation.csv",
            m5_dir / "sales_train_validation.csv",
        ]
    else:
        sales_candidates = [
            m5_dir / "sales_train_validation.csv",
            m5_dir / "sales_train_evaluation.csv",
        ]

    sales_path = next((p for p in sales_candidates if p.exists()), None)
    calendar_path = m5_dir / "calendar.csv"
    prices_path = m5_dir / "sell_prices.csv"

    missing: list[str] = []
    if sales_path is None:
        missing.append("sales_train_evaluation.csv (or sales_train_validation.csv)")
    if not calendar_path.exists():
        missing.append("calendar.csv")
    if not prices_path.exists():
        missing.append("sell_prices.csv")

    if missing:
        missing_str = ", ".join(missing)
        raise FileNotFoundError(
            f"Missing Walmart M5 file(s) in '{m5_dir}': {missing_str}.\n"
            "Download them from Kaggle ('m5-forecasting-accuracy') and place them there, "
            "or run with `--source synthetic` for zero-setup development."
        )

    assert sales_path is not None
    return sales_path, calendar_path, prices_path


def load_m5_sales(
    m5_dir: str | Path,
    scope: M5Scope = "sample",
    state_id: str = "CA",
    store_id: str = "CA_1",
    sample_max_items: int = 300,
    prefer_evaluation: bool = True,
) -> pl.DataFrame:
    """Load, filter, unpivot, and join M5 CSVs into the canonical `sales_daily` schema.

    Args:
        m5_dir: Directory containing raw M5 CSV files.
        scope: `"sample"` (1 store, up to `sample_max_items` SKUs) or `"state"` (entire state).
        state_id: State filter used for `"state"` scope and SNAP column mapping (CA, TX, or WI).
        store_id: Store filter used for `"sample"` scope (e.g., CA_1).
        sample_max_items: Maximum SKUs loaded when `scope="sample"`.
        prefer_evaluation: Prefer `sales_train_evaluation.csv` over validation file.

    Returns:
        Polars DataFrame matching `SALES_DAILY_COLUMNS`.
    """
    m5_path = Path(m5_dir)
    sales_path, calendar_path, prices_path = _resolve_m5_files(m5_path, prefer_evaluation)

    state_key = state_id.upper()
    if state_key not in _SNAP_BY_STATE:
        expected = sorted(_SNAP_BY_STATE)
        raise ValueError(f"Unsupported M5 state_id '{state_id}'. Expected one of {expected}.")

    # Infer sales columns from header without loading the full CSV into memory.
    sales_lf = pl.scan_csv(sales_path)
    all_sales_cols = sales_lf.collect_schema().names()
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [col for col in all_sales_cols if col.startswith("d_") and col[2:].isdigit()]

    if not day_cols:
        raise ValueError(f"No daily sales columns (d_1, d_2, ...) found in {sales_path}")

    # Filter BEFORE unpivoting to avoid blowing up RAM on wide M5 tables.
    if scope == "sample":
        filtered_sales_lf = (
            sales_lf.filter(pl.col("store_id") == store_id)
            .sort("id")
            .head(sample_max_items)
        )
    elif scope == "state":
        filtered_sales_lf = sales_lf.filter(pl.col("state_id") == state_key)
    else:
        raise ValueError(f"Unsupported scope '{scope}'. Expected 'sample' or 'state'.")

    long_sales_lf = filtered_sales_lf.unpivot(
        index=id_cols,
        on=day_cols,
        variable_name="d",
        value_name="sales",
    ).with_columns(
        pl.col("d").str.strip_prefix("d_").cast(pl.Int32).alias("d_idx"),
        pl.col("sales").cast(pl.Float32),
    )

    # Calendar lazy scan: map each row's state_id to its matching SNAP column.
    calendar_lf = pl.scan_csv(calendar_path).select(
        [
            pl.col("d"),
            pl.col("date").str.to_date("%Y-%m-%d").alias("date"),
            pl.col("wm_yr_wk").cast(pl.Int32),
            pl.col("wday").cast(pl.Int8),
            pl.col("month").cast(pl.Int8),
            pl.col("year").cast(pl.Int16),
            pl.col("event_name_1").cast(pl.String),
            pl.col("event_type_1").cast(pl.String),
            pl.col("snap_CA").cast(pl.Int8),
            pl.col("snap_TX").cast(pl.Int8),
            pl.col("snap_WI").cast(pl.Int8),
        ]
    )

    # Prices lazy scan filtered to the target store/state prefix when possible.
    prices_lf = pl.scan_csv(prices_path).select(
        [
            pl.col("store_id").cast(pl.String),
            pl.col("item_id").cast(pl.String),
            pl.col("wm_yr_wk").cast(pl.Int32),
            pl.col("sell_price").cast(pl.Float32),
        ]
    )
    if scope == "sample":
        prices_lf = prices_lf.filter(pl.col("store_id") == store_id)
    else:
        prices_lf = prices_lf.filter(pl.col("store_id").str.starts_with(f"{state_key}_"))

    joined_lf = (
        long_sales_lf.join(calendar_lf, on="d", how="inner")
        .join(prices_lf, on=["store_id", "item_id", "wm_yr_wk"], how="left")
        .with_columns(
            pl.when(pl.col("state_id") == "CA")
            .then(pl.col("snap_CA"))
            .when(pl.col("state_id") == "TX")
            .then(pl.col("snap_TX"))
            .otherwise(pl.col("snap_WI"))
            .cast(pl.Int8)
            .alias("snap"),
            pl.lit(0, dtype=pl.Int8).alias("is_regime_shift"),
        )
        .select(SALES_DAILY_COLUMNS)
        .sort(["id", "date"])
    )

    df = joined_lf.collect()
    if df.height == 0:
        raise ValueError(
            f"M5 loader produced 0 rows for scope='{scope}', "
            f"state_id='{state_id}', store_id='{store_id}'."
        )
    return df
