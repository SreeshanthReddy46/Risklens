from __future__ import annotations

import pandas as pd

from risklens.features.aggregates import compute_aggregates_from_history
from risklens.features.base import compute_base_and_time_row
from risklens.features.velocity import compute_velocity_from_history


def test_velocity_strictly_excludes_current_or_future_timestamps() -> None:
    past_events = [
        (1000.0, 500.0),
        (4500.0, 1200.0),
        (4600.0, 9999.0),  # Equal to current_ts -> must be excluded
        (5000.0, 8888.0),  # Future -> must be excluded
    ]
    vel = compute_velocity_from_history(current_ts=4600.0, past_events=past_events)
    assert vel["tx_count_1h"] == 1.0
    assert vel["tx_amount_sum_1h"] == 1200.0
    assert vel["tx_count_24h"] == 2.0
    assert vel["tx_amount_sum_24h"] == 1700.0


def test_aggregates_cold_start_and_history() -> None:
    cold = compute_aggregates_from_history(1000.0, [], set(), set())
    assert cold["amount_zscore_entity"] == 0.0
    assert cold["entity_distinct_devices"] == 0.0

    warm = compute_aggregates_from_history(
        current_amount=5000.0,
        past_amounts=[1000.0, 1000.0, 1000.0],
        past_devices={"dev_1", "dev_2"},
        past_receivers={"rcv_1"},
    )
    assert warm["entity_amt_mean"] == 1000.0
    assert warm["entity_distinct_devices"] == 2.0
    assert warm["amount_zscore_entity"] > 10.0


def test_base_and_time_row_night_and_round_amount() -> None:
    # 2026-07-01 02:30:00 UTC -> epoch 1782873000
    row = compute_base_and_time_row(
        tx={"amount": 25000.0, "timestamp": 1782873000.0, "email_domain_p": "a.com", "email_domain_r": "a.com"},
        last_tx_ts=1782872700.0,
        first_seen_ts=1782000000.0,
    )
    assert row["is_night_tx"] == 1.0
    assert row["is_round_amount"] == 1.0
    assert row["email_domains_match"] == 1.0
    assert row["secs_since_last_tx"] == 300.0