from __future__ import annotations

import pandas as pd

from risklens.data.download import ingest_raw_datasets
from risklens.data.schema import UnifiedTransactionSchema, assert_no_leaky_columns
from risklens.utils.config import load_yaml, resolve_path
from risklens.utils.io import read_parquet, write_parquet
from risklens.utils.logging import get_logger

logger = get_logger(__name__)

def validate_transaction(df: pd.DataFrame, min_rows: int = 100) -> pd.DataFrame:
    """Run strict Pandera schema validation, leakage column assertions, and timestamp ordering."""
    assert_no_leaky_columns(list(df.columns))

    if len(df) < min_rows:
        raise ValueError(f"Dataset too small: {len(df)} rows < min_rows: {min_rows}")

    df = df.drop_duplicates(subset=["transaction_id"], keep="first").copy()
    df = df.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)

    validate_df = UnifiedTransactionSchema.validate(df, lazy=False)
    fraud_rate = float(validate_df["is_fraud"].mean())
    if not (0.0001 <= fraud_rate <= 0.50):
        raise ValueError(f"Implausible fraud base rate detected: {fraud_rate:.6f}")

    logger.info(f"Pandera validation passed: {len(validate_df):,} rows, fraud_rate={fraud_rate:.4%}")
    return validate_df


def run_validation_stage(config_path: str = "configs/data.yaml") -> pd.DataFrame:
    cfg = load_yaml(config_path)
    raw_parquet = resolve_path("data/raw/unified_raw.parquet")
    if raw_parquet.exists():
        df = read_parquet(raw_parquet)
    else:
        df = ingest_raw_datasets(config_path)
        write_parquet(df, raw_parquet)

    validated = validate_transaction(df, min_rows=int(cfg["unified_schema"].get("min_rows_required", 1000)))
    out_path = cfg["unified_schema"]["interim_path"]
    write_parquet(validated, out_path)
    logger.info(f"wrote validated dataset to {out_path}")
    return validated

if __name__ == "__main__":
    run_validation_stage()
