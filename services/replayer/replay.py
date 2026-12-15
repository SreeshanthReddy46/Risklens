from __future__ import annotations

import argparse
import time

import httpx
import pandas as pd


def run_replayer(
    api_url: str = "http://localhost:8000",
    data_path: str = "data/interim/test_raw.parquet",
    speed: float = 20.0,
    limit: int = 500,
) -> None:
    df = pd.read_parquet(data_path).head(limit)
    print(f"Streaming {len(df)} transactions to {api_url}/v1/score at {speed}x replay speed...")

    latencies: list[float] = []
    actions: dict[str, int] = {"approve": 0, "step_up": 0, "review": 0, "block": 0}

    with httpx.Client(base_url=api_url, timeout=10.0) as client:
        for _, row in df.iterrows():
            payload = {
                "transaction_id": str(row["transaction_id"]),
                "timestamp": float(row["timestamp"]),
                "sender_id": str(row["sender_id"]),
                "receiver_id": str(row["receiver_id"]),
                "amount": float(row["amount"]),
                "transaction_type": str(row["transaction_type"]),
                "device_id": str(row["device_id"]),
                "channel": str(row["channel"]),
                "device_type": str(row.get("device_type", "mobile")),
                "product_cd": str(row.get("product_cd", row["transaction_type"])),
                "card_type": str(row.get("card_type", "upi_vpa")),
                "card_category": str(row.get("card_category", "debit")),
                "email_domain_p": str(row.get("email_domain_p", "upi.handle")),
                "email_domain_r": str(row.get("email_domain_r", "peer.upi")),
            }
            resp = client.post("/v1/score", json=payload)
            resp.raise_for_status()
            body = resp.json()
            latencies.append(float(body["latency_ms"]))
            act = str(body["action"])
            actions[act] = actions.get(act, 0) + 1

            if speed > 0:
                time.sleep(max(0.005, 0.25 / speed))

    if latencies:
        s = sorted(latencies)
        p95 = s[int(0.95 * (len(s) - 1))]
        print(f"Replay finished | count={len(s)} | p95_latency_ms={p95:.2f} | actions={actions}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RiskLens Live Transaction Replayer")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--data-path", default="data/interim/test_raw.parquet")
    parser.add_argument("--speed", type=float, default=25.0)
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()
    run_replayer(api_url=args.api_url, data_path=args.data_path, speed=args.speed, limit=args.limit)