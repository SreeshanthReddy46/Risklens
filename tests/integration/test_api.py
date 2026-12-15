from __future__ import annotations

from fastapi.testclient import TestClient

from risklens.serving.app import create_app
from risklens.serving.predictor import RiskLensScoringService


def test_api_score_cases_label_and_simulate(api_service: RiskLensScoringService) -> None:
    app = create_app(scoring_service=api_service)
    client = TestClient(app)

    health = client.get("/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    tx_payload = {
        "transaction_id": "tx_api_001",
        "timestamp": 1782873000.0,
        "sender_id": "ent_api_1",
        "receiver_id": "rcv_api_1",
        "amount": 85000.0,
        "transaction_type": "TRANSFER",
        "device_id": "dev_api_1",
        "channel": "upi_app",
    }
    resp = client.post("/v1/score", json=tx_payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["transaction_id"] == "tx_api_001"
    assert body["action"] in {"approve", "step_up", "review", "block"}
    assert "latency_ms" in body

    # Verify case detail + analyst feedback loop
    detail = client.get("/v1/cases/tx_api_001")
    assert detail.status_code == 200
    assert "llm_explanation" in detail.json()

    labelled = client.post(
        "/v1/cases/tx_api_001/label",
        json={"label": 1, "analyst_id": "sreeshanth", "notes": "Confirmed mule account"},
    )
    assert labelled.status_code == 200
    assert labelled.json()["ground_truth_label"] == 1

    # Verify threshold simulator endpoint
    sim = client.post(
        "/v1/simulate/threshold",
        json={"t_low": 0.08, "t_mid": 0.35, "t_high": 0.72},
    )
    assert sim.status_code == 200
    assert "total_cost_inr" in sim.json()