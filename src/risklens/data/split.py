from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from risklens.utils.config import load_yaml
from risklens.utils.io import read_parquet, write_parquet
from risklens.utils.logging import get_logger

logger = get_logger(__name__)

SECONDS_PER_DAY = 86_400.0


@dataclass(frozen=True)
class PurgedSplitResult:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    train_end_ts: float
    val_start_ts: float
    val_end_ts: float
    test_start_ts: float
    purged_rows: int


def purged_time_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    purge_days: float = 7.0,
) -> PurgedSplitResult:
    """
    Chronologically split transactions into train / val / test sets with a strict
    purge gap between boundaries so delayed chargeback labels and rolling windows
    never leak across split horizons.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    ordered = df.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    if n < 50:
        raise ValueError("Insufficient transactions for purged chronological split.")

    purge_sec = float(purge_days) * SECONDS_PER_DAY
    train_cutoff_idx = int(n * train_ratio)
    train_end_ts = float(ordered.loc[train_cutoff_idx - 1, "timestamp"])
    val_start_ts = train_end_ts + purge_sec

    post_purge_1 = ordered[ordered["timestamp"] >= val_start_ts]
    if post_purge_1.empty:
        raise ValueError(
            f"Purge gap of {purge_days} days exceeds remaining time span after train split."
        )

    val_target_count = max(1, int(n * val_ratio))
    val_end_pos = min(len(post_purge_1) - 1, val_target_count - 1)
    val_end_ts = float(post_purge_1.iloc[val_end_pos]["timestamp"])
    test_start_ts = val_end_ts + purge_sec

    train_df = ordered[ordered["timestamp"] <= train_end_ts].reset_index(drop=True)
    val_df = ordered[
        (ordered["timestamp"] >= val_start_ts) & (ordered["timestamp"] <= val_end_ts)
    ].reset_index(drop=True)
    test_df = ordered[ordered["timestamp"] >= test_start_ts].reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            f"Empty split produced (train={len(train_df)}, val={len(val_df)}, test={len(test_df)}). "
            "Check time span or purge_days."
        )

    purged_rows = n - (len(train_df) + len(val_df) + len(test_df))
    logger.info(
        f"Purged time split complete | train={len(train_df):,} | val={len(val_df):,} | "
        f"test={len(test_df):,} | purged_gap_rows={purged_rows:,} ({purge_days}d gaps)"
    )
    return PurgedSplitResult(
        train=train_df,
        val=val_df,
        test=test_df,
        train_end_ts=train_end_ts,
        val_start_ts=val_start_ts,
        val_end_ts=val_end_ts,
        test_start_ts=test_start_ts,
        purged_rows=purged_rows,
    )


def run_split_stage(
    data_config_path: str = "configs/data.yaml",
    params_path: str = "params.yaml",
) -> PurgedSplitResult:
    data_cfg = load_yaml(data_config_path)
    params = load_yaml(params_path)["split"]

    df = read_parquet(data_cfg["unified_schema"]["interim_path"])
    result = purged_time_split(
        df,
        train_ratio=float(params["train_ratio"]),
        val_ratio=float(params["val_ratio"]),
        test_ratio=float(params["test_ratio"]),
        purge_days=float(params["purge_days"]),
    )

    write_parquet(result.train, data_cfg["unified_schema"]["train_path"])
    write_parquet(result.val, data_cfg["unified_schema"]["val_path"])
    write_parquet(result.test, data_cfg["unified_schema"]["test_path"])
    return result


if __name__ == "__main__":
    run_split_stage()