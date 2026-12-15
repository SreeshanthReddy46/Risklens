from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from risklens.serving.schemas import DecisionAction


@dataclass(frozen=True)
class DecisionThresholds:
    t_low: float
    t_mid: float
    t_high: float


class CostDecisionEngine:
    """
    Maps calibrated fraud probabilities to operational actions (approve, step_up, review, block)
    using cost-optimized thresholds from `configs/serving.yaml`, plus failure-mode overrides
    defined in Blueprint Section 2.5.
    """

    def __init__(self, serving_cfg: dict[str, Any]) -> None:
        th = serving_cfg["thresholds"]
        self.thresholds = DecisionThresholds(
            t_low=float(th["t_low"]),
            t_mid=float(th["t_mid"]),
            t_high=float(th["t_high"]),
        )
        dp = serving_cfg.get("degraded_policy", {})
        self.high_value_step_up_inr = float(dp.get("high_value_step_up_inr", 15_000.0))
        self.high_value_review_inr = float(dp.get("high_value_review_inr", 75_000.0))
        self.rule_fallback_block_inr = float(dp.get("rule_fallback_block_inr", 150_000.0))

    def decide(
        self,
        fraud_probability: float,
        amount: float,
        degraded: bool = False,
        model_fallback_active: bool = False,
    ) -> DecisionAction:
        if model_fallback_active:
            if amount >= self.rule_fallback_block_inr:
                return "block"
            if amount >= self.high_value_review_inr:
                return "review"
            if amount >= self.high_value_step_up_inr or fraud_probability >= self.thresholds.t_mid:
                return "step_up"
            return "approve"

        if fraud_probability >= self.thresholds.t_high:
            action: DecisionAction = "block"
        elif fraud_probability >= self.thresholds.t_mid:
            action = "review"
        elif fraud_probability >= self.thresholds.t_low:
            action = "step_up"
        else:
            action = "approve"

        # Blueprint Sec 2.5: When Redis is unavailable (degraded=True), route high-value
        # transactions that would otherwise auto-approve to step-up verification.
        if degraded and action == "approve" and amount >= self.high_value_step_up_inr:
            return "step_up"

        return action