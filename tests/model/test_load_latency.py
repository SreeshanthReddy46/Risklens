from __future__ import annotations

from pathlib import Path

import fakeredis
import numpy as np

from risklens.serving.predictor import RiskLensScoringService
from risklens.serving.schemas import ScoreRequest


def test_p95_scoring_latency_under_50ms(tmp_path: Path) -> None:
    """Confirm real-time scoring satisfies the < 50 ms p95 latency SLA."""
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    service = RiskLensScoringService(
        redis_client=redis_client,
        database_url=f"sqlite:///{tmp_path / 'perf.db'}",
    )

    latencies: list[float] = []
    for i in range(150):
        req = ScoreRequest(
            transaction_id=f"perf_tx_{i}",
            timestamp=1_782_000_000.0 + i * 5.0,
            sender_id=f"ent_{i % 20}",
            receiver_id=f"rcv_{i % 15}",
            amount=1500.0 + (i % 10) * 500.0,
            transaction_type="TRANSFER",
            device_id=f"dev_{i % 20}",
            channel="upi_app",
        )
        res = service.score_transaction(req, persist_sync=False)
        latencies.append(res.latency_ms)

    p95 = float(np.percentile(latencies, 95))
    assert p95 < 50.0, f"p95 latency {p95:.2f} ms exceeded 50 ms target"