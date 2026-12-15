from __future__ import annotations

import json
import time
from typing import Any

import redis

from risklens.utils.config import get_settings, load_yaml
from risklens.utils.logging import get_logger

logger = get_logger(__name__)


class RedisFeatureStore:
    """
    Low-latency (< 8 ms) Redis online entity state store supporting rolling velocity
    events, entity behavioral histories, shared device/receiver sets, and graceful
    cold-start fallback if Redis is unavailable.
    """

    def __init__(self, redis_client: redis.Redis | None = None, config_path: str = "configs/features.yaml") -> None:
        cfg = load_yaml(config_path).get("redis", {})
        settings = get_settings()
        self.prefix = str(cfg.get("key_prefix", "risklens:entity:"))
        self.ttl = int(cfg.get("ttl_seconds", 604800))
        self.max_history = int(cfg.get("max_history_events", 50))
        timeout_sec = float(cfg.get("timeout_ms", 8)) / 1000.0

        if redis_client is not None:
            self.client = redis_client
        else:
            self.client = redis.Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=max(timeout_sec, 0.05),
                socket_timeout=max(timeout_sec, 0.05),
            )

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except Exception:
            return False

    def get_entity_state(
        self,
        sender_id: str,
        receiver_id: str,
        device_id: str,
    ) -> tuple[dict[str, Any], bool]:
        """
        Read prior entity history, graph counters, and sequence vectors in a single
        Redis pipeline round-trip. Returns (state_dict, degraded_flag).
        """
        t0 = time.perf_counter()
        try:
            pipe = self.client.pipeline(transaction=False)
            sender_key = f"{self.prefix}{sender_id}"
            dev_key = f"risklens:device:{device_id}:entities"
            rcv_key = f"risklens:receiver:{receiver_id}:entities"
            out_deg_key = f"risklens:sender:{sender_id}:out_deg"
            in_deg_key = f"risklens:receiver:{receiver_id}:in_deg"

            pipe.get(sender_key)
            pipe.scard(dev_key)
            pipe.sismember(dev_key, sender_id)
            pipe.scard(rcv_key)
            pipe.sismember(rcv_key, sender_id)
            pipe.get(out_deg_key)
            pipe.get(in_deg_key)

            raw_state, dev_card, dev_has_s, rcv_card, rcv_has_s, out_deg, in_deg = pipe.execute()

            state: dict[str, Any] = json.loads(raw_state) if raw_state else {
                "events": [],
                "devices": [],
                "receivers": [],
                "first_seen_ts": None,
                "last_tx_ts": None,
                "seq_steps": [],
            }

            shared_dev = max(0, int(dev_card or 0) - (1 if dev_has_s else 0))
            shared_rcv = max(0, int(rcv_card or 0) - (1 if rcv_has_s else 0))
            state["graph_counts"] = {
                "sender_out_degree": float(out_deg or 0),
                "receiver_in_degree": float(in_deg or 0),
                "shared_device_entity_count": float(shared_dev),
                "shared_receiver_entity_count": float(shared_rcv),
            }
            state["read_ms"] = (time.perf_counter() - t0) * 1000.0
            return state, False
        except Exception as exc:
            logger.warning(f"Redis unavailable during state read; using cold-start fallback: {exc}")
            return {
                "events": [],
                "devices": [],
                "receivers": [],
                "first_seen_ts": None,
                "last_tx_ts": None,
                "seq_steps": [],
                "graph_counts": None,
                "read_ms": (time.perf_counter() - t0) * 1000.0,
            }, True

    def update_entity_state(
        self,
        sender_id: str,
        receiver_id: str,
        device_id: str,
        timestamp: float,
        amount: float,
        seq_step_vector: list[float],
        prior_state: dict[str, Any],
    ) -> None:
        """Persist current transaction into entity history AFTER feature computation."""
        try:
            events: list[list[float]] = list(prior_state.get("events", []))
            events.append([float(timestamp), float(amount)])
            events.sort(key=lambda pair: pair[0])
            events = events[-self.max_history :]

            devices = list(dict.fromkeys([*prior_state.get("devices", []), device_id]))[-30:]
            receivers = list(dict.fromkeys([*prior_state.get("receivers", []), receiver_id]))[-30:]
            first_seen = prior_state.get("first_seen_ts")
            if first_seen is None or timestamp < float(first_seen):
                first_seen = float(timestamp)
            last_tx = prior_state.get("last_tx_ts")
            if last_tx is None or timestamp > float(last_tx):
                last_tx = float(timestamp)

            seq_steps = list(prior_state.get("seq_steps", []))
            seq_steps.append([float(x) for x in seq_step_vector])
            seq_steps = seq_steps[-15:]

            updated_payload = json.dumps(
                {
                    "events": events,
                    "devices": devices,
                    "receivers": receivers,
                    "first_seen_ts": first_seen,
                    "last_tx_ts": last_tx,
                    "seq_steps": seq_steps,
                }
            )

            pipe = self.client.pipeline(transaction=False)
            sender_key = f"{self.prefix}{sender_id}"
            dev_key = f"risklens:device:{device_id}:entities"
            rcv_key = f"risklens:receiver:{receiver_id}:entities"
            out_deg_key = f"risklens:sender:{sender_id}:out_deg"
            in_deg_key = f"risklens:receiver:{receiver_id}:in_deg"

            pipe.setex(sender_key, self.ttl, updated_payload)
            pipe.sadd(dev_key, sender_id)
            pipe.expire(dev_key, self.ttl)
            pipe.sadd(rcv_key, sender_id)
            pipe.expire(rcv_key, self.ttl)
            pipe.incr(out_deg_key)
            pipe.expire(out_deg_key, self.ttl)
            pipe.incr(in_deg_key)
            pipe.expire(in_deg_key, self.ttl)
            pipe.execute()
        except Exception as exc:
            logger.warning(f"Redis state write skipped (degraded mode): {exc}")