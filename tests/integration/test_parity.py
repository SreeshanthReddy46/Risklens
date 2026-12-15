from __future__ import annotations

import numpy as np
import pandas as pd

from risklens.features.online_store import RedisFeatureStore
from risklens.features.pipeline import FeaturePipeline


def test_offline_online_feature_parity(fake_redis_store: RedisFeatureStore) -> None:
    """
    Verify that streaming transactions sequentially through `transform_online` produces
    identical base, temporal, velocity, and entity aggregate features as batch `fit_transform_splits`.
    """
    events = pd.DataFrame(
        [
            {
                "transaction_id": "t1",
                "timestamp": 1_780_000_000.0,
                "sender_id": "ent_parity_1",
                "receiver_id": "rcv_a",
                "amount": 1200.0,
                "transaction_type": "TRANSFER",
                "device_id": "dev_1",
                "device_type": "mobile",
                "channel": "upi_app",
                "product_cd": "TRANSFER",
                "card_type": "upi_vpa",
                "card_category": "debit",
                "email_domain_p": "gmail.com",
                "email_domain_r": "peer.upi",
                "source_dataset": "synthetic",
                "is_fraud": 0,
            },
            {
                "transaction_id": "t2",
                "timestamp": 1_780_000_900.0,
                "sender_id": "ent_parity_1",
                "receiver_id": "rcv_b",
                "amount": 4800.0,
                "transaction_type": "TRANSFER",
                "device_id": "dev_2",
                "device_type": "mobile",
                "channel": "upi_app",
                "product_cd": "TRANSFER",
                "card_type": "upi_vpa",
                "card_category": "debit",
                "email_domain_p": "gmail.com",
                "email_domain_r": "peer.upi",
                "source_dataset": "synthetic",
                "is_fraud": 1,
            },
        ]
    )

    pipeline = FeaturePipeline()
    batch_df, _, _ = pipeline.fit_transform_splits(events, events.iloc[:1], events.iloc[:1])

    online_rows = []
    for _, row in events.iterrows():
        feats, degraded = pipeline.transform_online(
            row.to_dict(), store=fake_redis_store, update_store=True
        )
        assert not degraded
        online_rows.append(feats)

    parity_cols = [
        "log_amount",
        "secs_since_last_tx",
        "tx_count_1h",
        "tx_amount_sum_1h",
        "entity_amt_mean",
        "entity_distinct_devices",
        "entity_distinct_receivers",
        "amount_zscore_entity",
    ]
    for i in range(len(events)):
        for col in parity_cols:
            np.testing.assert_allclose(
                float(batch_df.loc[i, col]),
                float(online_rows[i][col]),
                rtol=1e-5,
                atol=1e-5,
                err_msg=f"Parity mismatch at row={i}, col={col}",
            )