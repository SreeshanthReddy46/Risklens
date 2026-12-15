from __future__ import annotations

import pandas as pd
import pytest

from risklens.data.schema import UnifiedTransactionSchema, assert_no_leaky_columns
from risklens.data.validate import validate_transactions


def test_schema_rejects_leaky_paysim_balance_columns(sample_raw_df: pd.DataFrame) -> None:
    leaky = sample_raw_df.copy()
    leaky["oldbalanceOrg"] = 5000.0
    with pytest.raises(ValueError, match="Data leakage detected"):
        assert_no_leaky_columns(list(leaky.columns))


def test_schema_rejects_negative_amounts(sample_raw_df: pd.DataFrame) -> None:
    bad = sample_raw_df.head(50).copy()
    bad.loc[0, "amount"] = -150.0
    with pytest.raises(Exception):
        UnifiedTransactionSchema.validate(bad)


def test_validate_transactions_passes_clean_data(sample_raw_df: pd.DataFrame) -> None:
    validated = validate_transactions(sample_raw_df, min_rows=100)
    assert len(validated) == len(sample_raw_df)
    assert validated["timestamp"].is_monotonic_increasing