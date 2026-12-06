from __future__ import annotations

from typing import List

import pandera as pa
from pandera.typing import Series

class UnifiedTransactionSchema(pa.DataFrameModel):
    """"Canonical schema enforced across IEEE-CIS, PaySim, and live API traffic."""

    transaction_id: Series[str] = pa.Field(unique=True, nullable=False)
    timestamp: Series[float] = pa.Field(gt=0, nullable=False)
    sender_id: Series[str] = pa.Field(nullable=False)
    receiver_id: Series[str] = pa.Field(nullable=False)
    amount: Series[float] = pa.Field(gt=0, le=1e9, nullable=False)
    transaction_type = Series[str] = pa.Field(isin=["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT", "W", "H", "C", "S", "R"], nullable=False)
    device_id: Series[str] = pa.Field(nullable=False)
    device_type: Series[str] = pa.Field(nullable=False)
    channel: Series[str] = pa.Field(nullable=False)
    product_cd: Series[str] = pa.Field(nullable=False)
    card_type: Series[str] = pa.Field(nullable=False)
    card_category: Series[str] = pa.Field(nullable=False)
    email_domain_p: Series[str] = pa.Field(nullable=False)
    email_domain_r: Series[str] = pa.Field(nullable=False)
    source_datasets: Series[str] = pa.Field(isin=["ieee_cis", "paysim", "synthetic"], nullable=False)
    is_fraud: Series[int] = pa.Field(isin=[0,1] ,nullable=False)

    class Config:
        strict = False,
        coerce = True

FORBIDDEN_LEAKY_COLUMNS = frozenset({
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "isFlaggedFraud",
})

def assert_no_leaky_columns(columns: list[str]) -> None:
    """Fail loudly if post-transaction simulator balance columns remain in the frame."""
    leaked = FORBIDDEN_LEAKY_COLUMNS.intersection(columns)
    if leaked:
        raise ValueError(f"Data leakage detected! Forbidden columns: {sorted(leaked)}")