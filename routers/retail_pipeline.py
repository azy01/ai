import pandas as pd
from fastapi import APIRouter, HTTPException, Depends
from schemas.retail import (
    RetailBatchIngestRequest,
    RetailCleanResponse,
    ForecastingDatasetResponse,
)
from services.retail_cleaner import RetailCleanerService

router = APIRouter(prefix="/retail", tags=["Retail Data Engineering & Forecasting"])

_cleaner_service = RetailCleanerService()


def get_cleaner_service() -> RetailCleanerService:
    return _cleaner_service


@router.post("/clean-and-mask", response_model=RetailCleanResponse)
async def clean_and_mask_retail_data(
    payload: RetailBatchIngestRequest,
    service: RetailCleanerService = Depends(get_cleaner_service),
):
    """
    Ingests raw retail transactions, handles null values (via median, zero, or interpolation),
    and masks sensitive identifiers (customer_id, card_number) using salted cryptographic hashing.
    """
    if not payload.transactions:
        raise HTTPException(status_code=400, detail="Transaction list cannot be empty.")

    cleaned_df, stats = service.clean_and_mask_dataset(
        raw_records=payload.transactions,
        null_strategy=payload.handle_nulls_strategy,
        mask_fields=payload.mask_fields,
    )

    sample = cleaned_df.head(10).to_dict(orient="records")
    # Convert numpy types to native Python types for JSON serialization
    safe_sample = []
    for row in sample:
        safe_row = {}
        for k, v in row.items():
            if isinstance(v, pd.Timestamp):
                safe_row[k] = v.isoformat()
            elif pd.isna(v):
                safe_row[k] = None
            else:
                safe_row[k] = v
        safe_sample.append(safe_row)

    dtypes = {col: str(dtype) for col, dtype in cleaned_df.dtypes.items()}

    return RetailCleanResponse(
        total_received=stats["total_received"],
        cleaned_rows=stats["cleaned_rows"],
        dropped_rows=stats["dropped_rows"],
        masked_columns=stats["masked_columns"],
        sample_records=safe_sample,
        column_data_types=dtypes,
    )


@router.post("/forecasting-export", response_model=ForecastingDatasetResponse)
async def export_forecasting_dataset(
    payload: RetailBatchIngestRequest,
    service: RetailCleanerService = Depends(get_cleaner_service),
):
    """
    Processes retail transactions, applies cleaning and masking, then aggregates
    into time-series daily aggregates (sales volume, net revenue) optimized for
    downstream forecasting algorithms (Prophet, ARIMA, LightGBM).
    """
    if not payload.transactions:
        raise HTTPException(status_code=400, detail="Transaction list cannot be empty.")

    cleaned_df, _ = service.clean_and_mask_dataset(
        raw_records=payload.transactions,
        null_strategy=payload.handle_nulls_strategy,
        mask_fields=payload.mask_fields,
    )

    if cleaned_df.empty:
        raise HTTPException(status_code=400, detail="No valid records remained after cleaning.")

    forecast_df = service.prepare_forecasting_dataset(cleaned_df)

    # Calculate summary metrics
    forecast_df["date_str"] = forecast_df["date"].astype(str)
    date_start = forecast_df["date_str"].min()
    date_end = forecast_df["date_str"].max()

    stores_count = (
        forecast_df["store_id"].nunique() if "store_id" in forecast_df.columns else 1
    )
    skus_count = (
        forecast_df["product_sku"].nunique() if "product_sku" in forecast_df.columns else 1
    )

    records = forecast_df.to_dict(orient="records")
    clean_records = []
    for r in records:
        r["date"] = str(r["date"])
        clean_records.append(r)

    return ForecastingDatasetResponse(
        total_rows=len(forecast_df),
        stores_count=stores_count,
        skus_count=skus_count,
        date_range_start=date_start,
        date_range_end=date_end,
        aggregated_preview=clean_records[:20],
    )

