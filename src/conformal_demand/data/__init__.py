"""Data engineering package: schemas, synthetic generator, M5 loader, and storage."""

from conformal_demand.data.m5_loader import load_m5_sales
from conformal_demand.data.schemas import (
    ITEMS_DIM_COLUMNS,
    SALES_DAILY_COLUMNS,
    ItemsDimSchema,
    SalesDailySchema,
    validate_items_dim,
    validate_sales_daily,
)
from conformal_demand.data.storage import build_items_dim, query_summary, write_gold_outputs
from conformal_demand.data.synthetic import (
    generate_synthetic_from_config,
    generate_synthetic_sales,
)

__all__ = [
    "ITEMS_DIM_COLUMNS",
    "SALES_DAILY_COLUMNS",
    "ItemsDimSchema",
    "SalesDailySchema",
    "build_items_dim",
    "generate_synthetic_from_config",
    "generate_synthetic_sales",
    "load_m5_sales",
    "query_summary",
    "validate_items_dim",
    "validate_sales_daily",
    "write_gold_outputs",
]
