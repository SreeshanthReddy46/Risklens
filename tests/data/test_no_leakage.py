from __future__ import annotations

import numpy as np
import pandas as pd

from risklens.data.split import purged_time_split
from risklens.features.aggregates import add_entity_aggregate_features
from risklens.features.velocity import add_velocity_features


def test_purged_time_split_enforces_strict_gap(sample_raw_df: pd.DataFrame) -> None:
    purge_days = 3.0
    res = purged_time_split(sample_raw_df, purge_days=purge_days)

    assert res.train["timestamp"].max() <= res.train_end_ts
    assert res.val["timestamp"].min() >= res.train_end_ts + purge_days * 86400.0
    assert res.test["timestamp"].min() >= res.val_end_ts + purge_days * 86400.0
    assert res.purged_rows > 0


def test_point_in_time_features_invariant_to_future_mutations(sample_raw_df: pd.DataFrame) -> None:
    """
    Core credibility test: mutating future transactions (timestamps > T) must produce
    bit-for-bit identical feature values for every transaction at or before T.
    """
    ordered = sample_raw_df.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
    cutoff_idx = len(ordered) // 2

    baseline_vel = add_velocity_features(ordered)
    baseline_full = add_entity_aggregate_features(baseline_vel)

    mutated = ordered.copy()
    mutated.loc[cutoff_idx + 1 :, "amount"] = 999_999.0
    mutated.loc[cutoff_idx + 1 :, "device_id"] = "dev_future_injected"
    mutated.loc[cutoff_idx + 1 :, "receiver_id"] = "rcv_future_injected"

    mutated_vel = add_velocity_features(mutated)
    mutated_full = add_entity_aggregate_features(mutated_vel)

    check_cols = [
        "tx_count_1h",
        "tx_amount_sum_1h",
        "tx_count_24h",
        "tx_amount_sum_24h",
        "entity_amt_mean",
        "entity_amt_std",
        "entity_distinct_devices",
        "amount_zscore_entity",
    ]
    for col in check_cols:
        np.testing.assert_allclose(
            baseline_full.loc[:cutoff_idx, col].to_numpy(),
            mutated_full.loc[:cutoff_idx, col].to_numpy(),
            rtol=1e-6,
            atol=1e-6,
            err_msg=f"Future leakage detected in column '{col}'",
        )