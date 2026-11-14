import hashlib
from typing import List, Dict, Any, Tuple
import pandas as pd
import numpy as np
from core.config import settings


class RetailCleanerService:
    """Pandas-based pipeline to clean retail transaction data, mask sensitive identifiers, and prepare forecasting-ready sets."""

    def __init__(self, salt: str = settings.SECRET_SALT):
        self.salt = salt

    def _hash_value(self, val: Any) -> str:
        """Computes a deterministic salted SHA-256 hash of an identifier."""
        if pd.isna(val) or val is None or val == "":
            return "ANONYMOUS"
        raw = f"{self.salt}_{str(val)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _mask_card(self, val: Any) -> str:
        """Masks payment card numbers, preserving only the last 4 digits."""
        if pd.isna(val) or val is None:
            return "N/A"
        clean = "".join(filter(str.isdigit, str(val)))
        if len(clean) >= 4:
            return f"****-****-****-{clean[-4:]}"
        return "****-CARD"

    def clean_and_mask_dataset(
        self,
        raw_records: List[Dict[str, Any]],
        null_strategy: str = "fill_median",
        mask_fields: List[str] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Cleans null values, applies salted masking to IDs, and validates numeric ranges."""
        if mask_fields is None:
            mask_fields = ["customer_id", "card_number", "payment_method"]

        df = pd.DataFrame(raw_records)
        total_received = len(df)

        if df.empty:
            return df, {
                "total_received": 0,
                "cleaned_rows": 0,
                "dropped_rows": 0,
                "masked_columns": mask_fields,
            }

        # 1. Drop rows missing essential keys
        essential_cols = [c for c in ["transaction_id", "product_sku"] if c in df.columns]
        before_drop = len(df)
        df.dropna(subset=essential_cols, inplace=True)
        dropped_rows = before_drop - len(df)

        # 2. Handle numeric nulls
        numeric_cols = [c for c in ["quantity", "unit_price", "discount"] if c in df.columns]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if null_strategy == "fill_median":
                median_val = df[col].median()
                df[col] = df[col].fillna(0.0 if pd.isna(median_val) else median_val)
            elif null_strategy == "fill_zero":
                df[col] = df[col].fillna(0.0)
            elif null_strategy == "interpolate":
                df[col] = df[col].interpolate().bfill().ffill()
            elif null_strategy == "drop":
                df.dropna(subset=[col], inplace=True)

        # Enforce non-negative values
        for col in numeric_cols:
            df[col] = df[col].clip(lower=0.0)

        # 3. Mask sensitive identifiers
        for col in mask_fields:
            if col in df.columns:
                if "card" in col.lower():
                    df[col] = df[col].apply(self._mask_card)
                else:
                    df[col] = df[col].apply(self._hash_value)

        # 4. Standardize timestamps
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            df["timestamp"] = df["timestamp"].fillna(pd.Timestamp.now())

        cleaned_rows = len(df)

        stats = {
            "total_received": total_received,
            "cleaned_rows": cleaned_rows,
            "dropped_rows": dropped_rows,
            "masked_columns": [c for c in mask_fields if c in df.columns],
        }
        return df, stats

    def prepare_forecasting_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregates cleaned transactions into a time-series ready format for forecasting models."""
        if df.empty:
            return pd.DataFrame()

        work_df = df.copy()
        if "timestamp" in work_df.columns:
            work_df["date"] = pd.to_datetime(work_df["timestamp"]).dt.date
        else:
            work_df["date"] = pd.Timestamp.now().date()

        # Compute net sales per transaction
        unit_price = work_df["unit_price"] if "unit_price" in work_df.columns else 0.0
        discount = work_df["discount"] if "discount" in work_df.columns else 0.0
        quantity = work_df["quantity"] if "quantity" in work_df.columns else 1.0
        work_df["net_revenue"] = quantity * (unit_price - discount).clip(lower=0.0)

        group_cols = ["date"]
        if "store_id" in work_df.columns:
            group_cols.append("store_id")
        if "product_sku" in work_df.columns:
            group_cols.append("product_sku")

        aggregated = (
            work_df.groupby(group_cols)
            .agg(
                sales_volume=("quantity", "sum"),
                total_net_revenue=("net_revenue", "sum"),
                transaction_count=("quantity", "count"),
            )
            .reset_index()
        )
        return aggregated

