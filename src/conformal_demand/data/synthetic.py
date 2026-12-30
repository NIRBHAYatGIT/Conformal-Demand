"""Reproducible synthetic retail demand generator mirroring Walmart M5 traits.

Why start synthetic-first?
- Runs in ~1-2 seconds on any laptop CPU with zero Kaggle credentials.
- Includes realistic retail messiness: intermittent zeros, weekend bumps,
  SNAP monthly spikes, holidays, and price elasticity.
- Injects a KNOWN regime shift (mean shift + volatility spike) in the final
  `regime_shift_days` window so Phase 3 can visually prove Adaptive Conformal
  Inference (ACI) recovers coverage while static Split Conformal falls behind.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl

from conformal_demand.data.schemas import SALES_DAILY_COLUMNS

# Fixed annual holiday anchors (month, day) -> (event_name, event_type).
_HOLIDAYS: dict[tuple[int, int], tuple[str, str]] = {
    (1, 1): ("NewYear", "National"),
    (2, 14): ("ValentinesDay", "Cultural"),
    (7, 4): ("IndependenceDay", "National"),
    (10, 31): ("Halloween", "Cultural"),
    (11, 27): ("Thanksgiving", "National"),
    (12, 25): ("Christmas", "National"),
}

# Category base price ranges (min, max) and demand dispersion profile.
_CAT_PROFILES: dict[str, dict[str, float]] = {
    "FOODS": {"price_low": 1.8, "price_high": 9.5, "base_low": 1.2, "base_high": 14.0},
    "HOUSEHOLD": {"price_low": 3.5, "price_high": 18.0, "base_low": 0.6, "base_high": 6.5},
    "HOBBIES": {"price_low": 4.0, "price_high": 28.0, "base_low": 0.25, "base_high": 3.2},
}


def _build_calendar(start_date_str: str, num_days: int) -> pl.DataFrame:
    """Create an M5-aligned calendar table with wday (1=Sat..7=Fri) and SNAP."""
    start = date.fromisoformat(start_date_str)
    dates = [start + timedelta(days=offset) for offset in range(num_days)]

    d_idx = np.arange(1, num_days + 1, dtype=np.int32)
    # Match M5 weekday encoding: Sat=1, Sun=2, Mon=3, Tue=4, Wed=5, Thu=6, Fri=7.
    wday = np.array([((d.isoweekday() + 1) % 7) + 1 for d in dates], dtype=np.int8)
    month = np.array([d.month for d in dates], dtype=np.int8)
    year = np.array([d.year for d in dates], dtype=np.int16)

    event_name_1: list[str | None] = []
    event_type_1: list[str | None] = []
    for d in dates:
        holiday = _HOLIDAYS.get((d.month, d.day))
        if holiday is not None:
            event_name_1.append(holiday[0])
            event_type_1.append(holiday[1])
        else:
            event_name_1.append(None)
            event_type_1.append(None)

    # SNAP benefits typically hit during the first 10 days of the month in CA.
    snap = np.array([1 if d.day <= 10 else 0 for d in dates], dtype=np.int8)

    return pl.DataFrame(
        {
            "date": pl.Series("date", dates, dtype=pl.Date),
            "d_idx": pl.Series("d_idx", d_idx, dtype=pl.Int32),
            "wday": pl.Series("wday", wday, dtype=pl.Int8),
            "month": pl.Series("month", month, dtype=pl.Int8),
            "year": pl.Series("year", year, dtype=pl.Int16),
            "event_name_1": pl.Series("event_name_1", event_name_1, dtype=pl.String),
            "event_type_1": pl.Series("event_type_1", event_type_1, dtype=pl.String),
            "snap": pl.Series("snap", snap, dtype=pl.Int8),
        }
    )


def generate_synthetic_sales(
    seed: int = 42,
    start_date: str = "2024-01-01",
    num_days: int = 540,
    regime_shift_days: int = 90,
    stores: list[dict[str, str]] | None = None,
    departments: list[dict[str, str]] | None = None,
    num_items_per_dept: int = 20,
) -> pl.DataFrame:
    """Generate a validated-ready synthetic `sales_daily` Polars DataFrame.

    Args:
        seed: Random seed for full reproducibility.
        start_date: ISO calendar start date (YYYY-MM-DD).
        num_days: Total daily observations per store-item series.
        regime_shift_days: Trailing days where demand mean and volatility shift.
        stores: List of `{"store_id": ..., "state_id": ...}` dicts.
        departments: List of `{"dept_id": ..., "cat_id": ...}` dicts.
        num_items_per_dept: Unique SKUs created per department in each store.

    Returns:
        Polars DataFrame matching `SALES_DAILY_COLUMNS`.
    """
    if num_days < 30:
        raise ValueError("num_days must be at least 30 for realistic retail seasonality.")
    if not (0 <= regime_shift_days < num_days):
        raise ValueError("regime_shift_days must satisfy 0 <= regime_shift_days < num_days.")

    rng = np.random.default_rng(seed)

    stores = stores or [
        {"store_id": "CA_1", "state_id": "CA"},
        {"store_id": "CA_2", "state_id": "CA"},
    ]
    departments = departments or [
        {"dept_id": "FOODS_1", "cat_id": "FOODS"},
        {"dept_id": "HOUSEHOLD_1", "cat_id": "HOUSEHOLD"},
        {"dept_id": "HOBBIES_1", "cat_id": "HOBBIES"},
    ]

    cal = _build_calendar(start_date, num_days)
    wday_arr = cal["wday"].to_numpy()
    month_arr = cal["month"].to_numpy()
    snap_arr = cal["snap"].to_numpy()
    has_event = cal["event_name_1"].is_not_null().to_numpy()
    t = np.arange(num_days, dtype=np.float64)

    # Flag the trailing regime-shift window (1 = shifted distribution, 0 = calm).
    shift_start = num_days - regime_shift_days
    is_shift = np.zeros(num_days, dtype=np.int8)
    if regime_shift_days > 0:
        is_shift[shift_start:] = 1

    # Shared seasonal multipliers (Fri/Sat/Sun uplift + modest annual wave).
    weekly_mult = np.where(np.isin(wday_arr, [1, 2, 7]), 1.28, 0.92)
    annual_mult = 1.0 + 0.14 * np.sin(2.0 * np.pi * (month_arr - 3) / 12.0)
    holiday_mult = np.where(has_event, 1.38, 1.0)

    chunks: list[pl.DataFrame] = []
    for store in stores:
        store_id = store["store_id"]
        state_id = store["state_id"]
        store_scale = float(rng.uniform(0.85, 1.20))

        for dept in departments:
            dept_id = dept["dept_id"]
            cat_id = dept["cat_id"]
            profile = _CAT_PROFILES.get(
                cat_id, {"price_low": 3.0, "price_high": 12.0, "base_low": 1.0, "base_high": 6.0}
            )

            for idx in range(1, num_items_per_dept + 1):
                item_id = f"{dept_id}_{idx:03d}"
                series_id = f"{item_id}_{store_id}"

                # Item-specific demand rate, intermittency, SNAP & price sensitivity.
                base_draw = float(rng.uniform(profile["base_low"], profile["base_high"]))
                base_rate = base_draw * store_scale
                zero_high = 0.15 if cat_id == "FOODS" else 0.35
                zero_low = 0.0 if cat_id == "FOODS" else 0.05
                zero_prob = float(rng.uniform(zero_low, zero_high))
                snap_low, snap_high = (0.05, 0.22) if cat_id == "FOODS" else (0.0, 0.08)
                snap_lift = 1.0 + snap_arr * float(rng.uniform(snap_low, snap_high))
                elasticity = float(rng.uniform(-1.6, -0.5))

                # Stepwise weekly retail price path with occasional promo drops.
                price_draw = float(rng.uniform(profile["price_low"], profile["price_high"]))
                base_price = round(price_draw, 2)
                n_weeks = (num_days // 7) + 2
                week_multipliers = rng.choice([0.85, 0.92, 1.0, 1.0, 1.0, 1.06, 1.12], size=n_weeks)
                price_arr = np.maximum(
                    0.50,
                    np.round(base_price * week_multipliers[np.arange(num_days) // 7], 2),
                ).astype(np.float32)
                price_mult = np.power(price_arr / base_price, elasticity)

                # Slight organic trend + injected abrupt regime shift in final window.
                trend_mult = 1.0 + 0.08 * (t / max(num_days - 1, 1))
                shift_mean_mult = np.where(is_shift == 1, float(rng.uniform(1.25, 1.65)), 1.0)
                mu = np.maximum(
                    0.05,
                    base_rate
                    * weekly_mult
                    * annual_mult
                    * holiday_mult
                    * snap_lift
                    * price_mult
                    * trend_mult
                    * shift_mean_mult,
                )

                # Overdispersed counts via Gamma-Poisson (Negative Binomial).
                # Regime shift also drops dispersion parameter `r` -> MUCH higher variance!
                r_calm = float(rng.uniform(4.0, 9.0))
                r_shift = max(0.8, r_calm * 0.28)
                shape = np.where(is_shift == 1, r_shift, r_calm)
                gamma_rate = rng.gamma(shape=shape, scale=mu / shape)
                sales = rng.poisson(lam=gamma_rate).astype(np.float32)

                # Inject intermittent zero-demand days (very common in retail M5).
                zero_mask = rng.random(num_days) < zero_prob
                sales[zero_mask] = 0.0

                chunks.append(
                    pl.DataFrame(
                        {
                            "id": pl.repeat(series_id, num_days, dtype=pl.String, eager=True),
                            "item_id": pl.repeat(item_id, num_days, dtype=pl.String, eager=True),
                            "dept_id": pl.repeat(dept_id, num_days, dtype=pl.String, eager=True),
                            "cat_id": pl.repeat(cat_id, num_days, dtype=pl.String, eager=True),
                            "store_id": pl.repeat(store_id, num_days, dtype=pl.String, eager=True),
                            "state_id": pl.repeat(state_id, num_days, dtype=pl.String, eager=True),
                            "date": cal["date"],
                            "d_idx": cal["d_idx"],
                            "sales": pl.Series("sales", sales, dtype=pl.Float32),
                            "sell_price": pl.Series("sell_price", price_arr, dtype=pl.Float32),
                            "wday": cal["wday"],
                            "month": cal["month"],
                            "year": cal["year"],
                            "event_name_1": cal["event_name_1"],
                            "event_type_1": cal["event_type_1"],
                            "snap": cal["snap"],
                            "is_regime_shift": pl.Series(
                                "is_regime_shift", is_shift, dtype=pl.Int8
                            ),
                        }
                    ).select(SALES_DAILY_COLUMNS)
                )

    return pl.concat(chunks, how="vertical").sort(["id", "date"])


def generate_synthetic_from_config(cfg: dict[str, Any]) -> pl.DataFrame:
    """Convenience wrapper building synthetic sales from `configs/data_config.yaml`."""
    syn = cfg["synthetic"]
    return generate_synthetic_sales(
        seed=int(syn["seed"]),
        start_date=str(syn["start_date"]),
        num_days=int(syn["num_days"]),
        regime_shift_days=int(syn["regime_shift_days"]),
        stores=list(syn["stores"]),
        departments=list(syn["departments"]),
        num_items_per_dept=int(syn["num_items_per_dept"]),
    )
