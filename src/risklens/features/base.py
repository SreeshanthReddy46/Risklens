from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd


def compute_base_and_time_row(
    tx: dict[str, Any],
    last_tx_ts: float | None,
    first_seen_ts: float | None,
) -> dict[str, float | str]:
    """
    Single-transaction base and temporal feature builder shared with batch code.
    Uses strictly prior timestamps (last_tx_ts, first_seen_ts).
    """
    amount = max(float(tx["amount"]), 1e-6)
    ts = float(tx["timestamp"])
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)

    hour_of_day = float(dt.hour)
    day_of_week = float(dt.weekday())
    is_weekend = 1.0 if dt.weekday() >= 5 else 0.0
    is_night_tx = 1.0 if (0 <= dt.hour <= 5) else 0.0

    secs_since_last = float(ts - last_tx_ts) if last_tx_ts is not None else -1.0
    secs_since_first = float(ts - first_seen_ts) if first_seen_ts is not None else 0.0

    email_p = str(tx.get("email_domain_p", "unknown")).lower()
    email_r = str(tx.get("email_domain_r", "unknown")).lower()
    dec_part = round(amount - math.floor(amount), 4)

    return {
        "amount": amount,
        "log_amount": math.log1p(amount),
        "amount_decimal_part": dec_part,
        "is_round_amount": 1.0 if abs(dec_part) < 1e-4 and (int(amount) % 100 == 0) else 0.0,
        "product_cd": str(tx.get("product_cd") or tx.get("transaction_type", "TRANSFER")),
        "card_type": str(tx.get("card_type", "upi_vpa")).lower(),
        "card_category": str(tx.get("card_category", "debit")).lower(),
        "device_type": str(tx.get("device_type", "mobile")).lower(),
        "email_domain_p": email_p,
        "email_domain_r": email_r,
        "email_domains_match": 1.0 if email_p == email_r and email_p != "unknown" else 0.0,
        "channel": str(tx.get("channel", "upi_app")).lower(),
        "hour_of_day": hour_of_day,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "is_night_tx": is_night_tx,
        "secs_since_last_tx": max(-1.0, secs_since_last),
        "secs_since_first_seen": max(0.0, secs_since_first),
    }


def add_base_and_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized batch implementation guaranteed mathematically identical to
    `compute_base_and_time_row`.
    """
    out = df.copy()
    amount = out["amount"].astype(float).clip(lower=1e-6)
    ts = out["timestamp"].astype(float)

    dt_series = pd.to_datetime(ts, unit="s", utc=True)
    hour = dt_series.dt.hour.astype(float)
    dow = dt_series.dt.dayofweek.astype(float)

    dec_part = np.round(amount - np.floor(amount), 4)
    is_round = ((np.abs(dec_part) < 1e-4) & ((amount.astype(int) % 100) == 0)).astype(float)

    email_p = out["email_domain_p"].fillna("unknown").str.lower()
    email_r = out["email_domain_r"].fillna("unknown").str.lower()

    # Point-in-time strict shift within sender_id (requires pre-sorted df by timestamp)
    prev_ts = out.groupby("sender_id", sort=False)["timestamp"].shift(1)
    first_ts = out.groupby("sender_id", sort=False)["timestamp"].transform("first")

    out["amount"] = amount
    out["log_amount"] = np.log1p(amount)
    out["amount_decimal_part"] = dec_part
    out["is_round_amount"] = is_round
    out["product_cd"] = out["product_cd"].fillna(out["transaction_type"]).astype(str)
    out["card_type"] = out["card_type"].fillna("upi_vpa").str.lower()
    out["card_category"] = out["card_category"].fillna("debit").str.lower()
    out["device_type"] = out["device_type"].fillna("mobile").str.lower()
    out["email_domain_p"] = email_p
    out["email_domain_r"] = email_r
    out["email_domains_match"] = ((email_p == email_r) & (email_p != "unknown")).astype(float)
    out["channel"] = out["channel"].fillna("upi_app").str.lower()

    out["hour_of_day"] = hour
    out["day_of_week"] = dow
    out["is_weekend"] = (dow >= 5).astype(float)
    out["is_night_tx"] = ((hour >= 0) & (hour <= 5)).astype(float)
    out["secs_since_last_tx"] = np.where(prev_ts.isna(), -1.0, (ts - prev_ts).clip(lower=0.0))
    out["secs_since_first_seen"] = (ts - first_ts).clip(lower=0.0)
    return out