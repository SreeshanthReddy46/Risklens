from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS_SECONDS = {
    "1h": 3600.0,
    "24h": 86_400.0,
    "7d": 604_800.0,
}


def compute_velocity_from_history(
    current_ts: float,
    past_events: list[tuple[float, float]],
) -> dict[str, float]:
    """
    Compute strict point-in-time velocity counters from prior (timestamp, amount) pairs
    where timestamp < current_ts. Used identically in online Redis serving and unit parity tests.
    """
    strictly_prior = [(ts, amt) for ts, amt in past_events if ts < current_ts]

    res: dict[str, float] = {}
    for label, win_sec in WINDOWS_SECONDS.items():
        cutoff = current_ts - win_sec
        in_win = [amt for ts, amt in strictly_prior if ts >= cutoff]
        res[f"tx_count_{label}"] = float(len(in_win))
        res[f"tx_amount_sum_{label}"] = float(sum(in_win))

    res["velocity_ratio_1h_to_24h"] = res["tx_count_1h"] / (res["tx_count_24h"] + 1.0)
    return res


def add_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fast O(N log N) point-in-time rolling window computation per sender using prefix sums
    and left-sided binary search (`ts_prev < ts_curr`). Zero future leakage.
    """
    n = len(df)
    out_cols = {
        "tx_count_1h": np.zeros(n, dtype=np.float64),
        "tx_amount_sum_1h": np.zeros(n, dtype=np.float64),
        "tx_count_24h": np.zeros(n, dtype=np.float64),
        "tx_amount_sum_24h": np.zeros(n, dtype=np.float64),
        "tx_count_7d": np.zeros(n, dtype=np.float64),
        "tx_amount_sum_7d": np.zeros(n, dtype=np.float64),
        "velocity_ratio_1h_to_24h": np.zeros(n, dtype=np.float64),
    }

    ts_all = df["timestamp"].to_numpy(dtype=np.float64)
    amt_all = df["amount"].to_numpy(dtype=np.float64)

    for _, group_idx in df.groupby("sender_id", sort=False).groups.items():
        idx = np.asarray(group_idx, dtype=np.int64)
        g_ts = ts_all[idx]
        g_amt = amt_all[idx]
        prefix_amt = np.concatenate(([0.0], np.cumsum(g_amt)))

        # side="left" strictly excludes current event and same-timestamp concurrent events
        right_bounds = np.searchsorted(g_ts, g_ts, side="left")

        for label, win_sec in WINDOWS_SECONDS.items():
            left_bounds = np.searchsorted(g_ts, g_ts - win_sec, side="left")
            counts = np.maximum(0, right_bounds - left_bounds).astype(np.float64)
            sums = prefix_amt[right_bounds] - prefix_amt[left_bounds]
            out_cols[f"tx_count_{label}"][idx] = counts
            out_cols[f"tx_amount_sum_{label}"][idx] = sums

    out_cols["velocity_ratio_1h_to_24h"] = out_cols["tx_count_1h"] / (
        out_cols["tx_count_24h"] + 1.0
    )

    result = df.copy()
    for col, values in out_cols.items():
        result[col] = values
    return result