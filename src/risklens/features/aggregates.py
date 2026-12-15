from __future__ import annotations

import math

import numpy as np
import pandas as pd


def compute_aggregates_from_history(
    current_amount: float,
    past_amounts: list[float],
    past_devices: set[str],
    past_receivers: set[str],
) -> dict[str, float]:
    """
    Compute strict point-in-time entity behavioral aggregates and amount deviation metrics
    using only transactions observed prior to the current event.
    """
    n = len(past_amounts)
    if n == 0:
        return {
            "entity_amt_mean": current_amount,
            "entity_amt_std": 0.0,
            "entity_amt_max": current_amount,
            "entity_distinct_devices": 0.0,
            "entity_distinct_receivers": 0.0,
            "amount_zscore_entity": 0.0,
            "amount_ratio_to_max": 1.0,
        }

    mean_amt = sum(past_amounts) / n
    if n > 1:
        var = sum((x - mean_amt) ** 2 for x in past_amounts) / (n - 1)
        std_amt = math.sqrt(max(var, 0.0))
    else:
        std_amt = 0.0

    max_amt = max(past_amounts)
    zscore = (current_amount - mean_amt) / (std_amt + 1.0)
    ratio_max = current_amount / (max_amt + 1e-6)

    return {
        "entity_amt_mean": float(mean_amt),
        "entity_amt_std": float(std_amt),
        "entity_amt_max": float(max_amt),
        "entity_distinct_devices": float(len(past_devices)),
        "entity_distinct_receivers": float(len(past_receivers)),
        "amount_zscore_entity": float(np.clip(zscore, -10.0, 25.0)),
        "amount_ratio_to_max": float(np.clip(ratio_max, 0.0, 50.0)),
    }


def add_entity_aggregate_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expanding point-in-time entity statistics (shifted by 1 event so only prior
    observations contribute). Matches `compute_aggregates_from_history` to floating precision.
    """
    result = df.copy()
    n = len(result)

    amt_mean = np.zeros(n, dtype=np.float64)
    amt_std = np.zeros(n, dtype=np.float64)
    amt_max = np.zeros(n, dtype=np.float64)
    distinct_devs = np.zeros(n, dtype=np.float64)
    distinct_rcvs = np.zeros(n, dtype=np.float64)
    zscores = np.zeros(n, dtype=np.float64)
    ratio_max = np.zeros(n, dtype=np.float64)

    amounts = result["amount"].to_numpy(dtype=np.float64)
    devices = result["device_id"].astype(str).to_numpy()
    receivers = result["receiver_id"].astype(str).to_numpy()

    for _, group_idx in result.groupby("sender_id", sort=False).groups.items():
        idx = np.asarray(group_idx, dtype=np.int64)
        seen_devs: set[str] = set()
        seen_rcvs: set[str] = set()
        running_sum = 0.0
        running_sq_sum = 0.0
        running_max = 0.0

        for step, row_i in enumerate(idx):
            curr_amt = amounts[row_i]
            if step == 0:
                amt_mean[row_i] = curr_amt
                amt_std[row_i] = 0.0
                amt_max[row_i] = curr_amt
                distinct_devs[row_i] = 0.0
                distinct_rcvs[row_i] = 0.0
                zscores[row_i] = 0.0
                ratio_max[row_i] = 1.0
            else:
                mean_v = running_sum / step
                if step > 1:
                    var_v = max(0.0, (running_sq_sum - (running_sum**2) / step) / (step - 1))
                    std_v = math.sqrt(var_v)
                else:
                    std_v = 0.0

                amt_mean[row_i] = mean_v
                amt_std[row_i] = std_v
                amt_max[row_i] = running_max
                distinct_devs[row_i] = float(len(seen_devs))
                distinct_rcvs[row_i] = float(len(seen_rcvs))
                zscores[row_i] = float(np.clip((curr_amt - mean_v) / (std_v + 1.0), -10.0, 25.0))
                ratio_max[row_i] = float(np.clip(curr_amt / (running_max + 1e-6), 0.0, 50.0))

            running_sum += curr_amt
            running_sq_sum += curr_amt * curr_amt
            if step == 0 or curr_amt > running_max:
                running_max = curr_amt
            seen_devs.add(devices[row_i])
            seen_rcvs.add(receivers[row_i])

    result["entity_amt_mean"] = amt_mean
    result["entity_amt_std"] = amt_std
    result["entity_amt_max"] = amt_max
    result["entity_distinct_devices"] = distinct_devs
    result["entity_distinct_receivers"] = distinct_rcvs
    result["amount_zscore_entity"] = zscores
    result["amount_ratio_to_max"] = ratio_max
    return result