from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEATURE_HUMAN_LABELS: dict[str, str] = {
    "amount": "Transaction amount (INR)",
    "log_amount": "Log transaction value",
    "is_round_amount": "Exact round-rupee transfer amount",
    "email_domains_match": "Sender and recipient email domain alignment",
    "hour_of_day": "Time of day (UTC hour)",
    "is_weekend": "Weekend transaction timing",
    "is_night_tx": "Late-night transaction window (00:00–05:59)",
    "secs_since_last_tx": "Seconds elapsed since prior transaction",
    "secs_since_first_seen": "Account tenure since first observation",
    "tx_count_1h": "1-hour transaction burst count",
    "tx_amount_sum_1h": "1-hour cumulative transfer volume",
    "tx_count_24h": "24-hour transaction velocity",
    "tx_amount_sum_24h": "24-hour cumulative transfer volume",
    "tx_count_7d": "7-day transaction frequency",
    "tx_amount_sum_7d": "7-day cumulative volume",
    "velocity_ratio_1h_to_24h": "Sudden 1h-to-24h velocity acceleration",
    "entity_amt_mean": "Sender historical mean amount",
    "entity_amt_std": "Sender historical amount volatility",
    "entity_amt_max": "Sender historical maximum amount",
    "entity_distinct_devices": "Count of distinct devices used by sender",
    "entity_distinct_receivers": "Count of distinct counterparties paid",
    "amount_zscore_entity": "Amount deviation (Z-score) vs sender baseline",
    "amount_ratio_to_max": "Ratio of transaction amount to sender historical max",
    "sender_out_degree": "Sender cumulative outbound graph degree",
    "receiver_in_degree": "Receiver cumulative inbound graph degree",
    "pagerank_score": "Graph PageRank centrality score",
    "component_size": "Connected payment ring component size",
    "shared_device_entity_count": "Other accounts sharing this device",
    "shared_receiver_entity_count": "Other accounts paying this receiver",
    "isolation_forest_score": "Isolation Forest behavioral outlier score",
    "autoencoder_recon_error": "Autoencoder reconstruction anomaly score",
}


@dataclass(frozen=True)
class ReasonCodeItem:
    code: str
    feature: str
    description: str
    direction: str  # "increases_risk" | "decreases_risk"
    weight: float
    feature_value: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "feature": self.feature,
            "description": self.description,
            "direction": self.direction,
            "weight": round(float(self.weight), 5),
            "feature_value": round(float(self.feature_value), 4),
        }


def build_top_reason_codes(
    shap_values: dict[str, float],
    feature_values: dict[str, float],
    top_k: int = 5,
) -> list[ReasonCodeItem]:
    """Convert raw per-feature attribution weights into standardized top-K reason codes."""
    ranked = sorted(shap_values.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
    reasons: list[ReasonCodeItem] = []

    for feat_name, raw_weight in ranked:
        direction = "increases_risk" if raw_weight >= 0.0 else "decreases_risk"
        clean_code = f"RC_{feat_name.upper()}"
        human_desc = FEATURE_HUMAN_LABELS.get(
            feat_name,
            f"Behavioral sequence/encoding feature ({feat_name})",
        )
        reasons.append(
            ReasonCodeItem(
                code=clean_code,
                feature=feat_name,
                description=human_desc,
                direction=direction,
                weight=float(raw_weight),
                feature_value=float(feature_values.get(feat_name, 0.0)),
            )
        )
    return reasons