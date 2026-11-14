from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field


class RetailTransaction(BaseModel):
    transaction_id: str
    store_id: str
    customer_id: Optional[str] = None
    product_sku: str
    timestamp: str
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    discount: Optional[float] = 0.0
    payment_method: Optional[str] = None
    card_number: Optional[str] = None


class RetailBatchIngestRequest(BaseModel):
    transactions: List[Dict[str, Any]] = Field(..., description="List of raw retail record dicts")
    handle_nulls_strategy: str = Field(
        default="fill_median",
        description="Strategy for numeric nulls: drop, fill_zero, fill_median, interpolate"
    )
    mask_fields: List[str] = Field(
        default_factory=lambda: ["customer_id", "card_number", "payment_method"],
        description="Fields to mask or hash for privacy"
    )


class RetailCleanResponse(BaseModel):
    total_received: int
    cleaned_rows: int
    dropped_rows: int
    masked_columns: List[str]
    sample_records: List[Dict[str, Any]]
    column_data_types: Dict[str, str]


class ForecastingDatasetResponse(BaseModel):
    total_rows: int
    stores_count: int
    skus_count: int
    date_range_start: str
    date_range_end: str
    aggregated_preview: List[Dict[str, Any]]

