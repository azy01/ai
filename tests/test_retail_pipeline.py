import pytest
from services.retail_cleaner import RetailCleanerService


def test_retail_cleaner_handles_nulls_and_masks_ids():
    cleaner = RetailCleanerService(salt="test_salt_123")
    sample_data = [
        {
            "transaction_id": "TX-1001",
            "store_id": "STORE-10",
            "customer_id": "CUST-9999",
            "product_sku": "SKU-ABC",
            "timestamp": "2026-10-28T09:00:00",
            "quantity": 3.0,
            "unit_price": 25.0,
            "discount": 5.0,
            "card_number": "4111111111114321",
        },
        {
            "transaction_id": "TX-1002",
            "store_id": "STORE-10",
            "customer_id": "CUST-8888",
            "product_sku": "SKU-XYZ",
            "timestamp": "2026-10-28T10:30:00",
            "quantity": None,  # Numeric null to be imputed
            "unit_price": 40.0,
            "discount": None,
            "card_number": "5500000000001234",
        },
        {
            "transaction_id": None,  # Missing essential key, should be dropped
            "store_id": "STORE-10",
            "product_sku": "SKU-INVALID",
        },
    ]

    cleaned_df, stats = cleaner.clean_and_mask_dataset(
        raw_records=sample_data,
        null_strategy="fill_median",
        mask_fields=["customer_id", "card_number"],
    )

    assert stats["total_received"] == 3
    assert stats["cleaned_rows"] == 2
    assert stats["dropped_rows"] == 1

    # Check that customer_id is hashed and does not contain raw string
    for val in cleaned_df["customer_id"]:
        assert "CUST-" not in val
        assert len(val) == 16  # hex prefix length

    # Check card number masking
    cards = list(cleaned_df["card_number"])
    assert cards[0] == "****-****-****-4321"
    assert cards[1] == "****-****-****-1234"

    # Check forecasting aggregation
    forecast_df = cleaner.prepare_forecasting_dataset(cleaned_df)
    assert not forecast_df.empty
    assert "sales_volume" in forecast_df.columns
    assert "total_net_revenue" in forecast_df.columns

