from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from risklens.utils.config import load_yaml


@dataclass(frozen=True)
class ThresholdOptimizationResult:
    t_low: float
    t_mid: float
    t_high: float
    total_cost_inr: float
    avg_cost_per_tx_inr: float
    approve_rate: float
    step_up_rate: float
    review_rate: float
    block_rate: float
    fraud_recall_caught: float


def compute_portfolio_inr_cost(
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts: np.ndarray,
    t_low: float,
    t_mid: float,
    t_high: float,
    cost_cfg: dict[str, Any],
) -> dict[str, float]:
    """
    Evaluate exact Rupee (INR) business loss across all 4 decision tiers:
      - approve   (p < t_low)
      - step_up   (t_low <= p < t_mid)
      - review    (t_mid <= p < t_high)
      - block     (p >= t_high)
    """
    c = cost_cfg["costs"]
    cb_fee = float(c["chargeback_fixed_fee_inr"])
    loss_ratio = float(c["fraud_principal_loss_ratio"])

    block_friction = float(c["false_block_friction_inr"])
    churn_cost = float(c["false_block_churn_prob"]) * float(c["customer_ltv_inr"])
    false_block_unit_cost = block_friction + churn_cost

    step_up_friction = float(c["step_up_friction_inr"])
    step_up_catch = float(c["step_up_fraud_catch_rate"])
    step_up_abandon = float(c["step_up_legit_abandon_rate"])

    review_unit_cost = (float(c["review_minutes_per_case"]) / 60.0) * float(
        c["analyst_hourly_rate_inr"]
    )
    review_catch = float(c["review_fraud_catch_rate"])

    is_fraud = y_true == 1
    is_legit = ~is_fraud

    act_approve = probs < t_low
    act_step_up = (probs >= t_low) & (probs < t_mid)
    act_review = (probs >= t_mid) & (probs < t_high)
    act_block = probs >= t_high

    missed_fraud_cost_per_tx = amounts * loss_ratio + cb_fee

    # 1. Approve costs: missed fraud pays principal + chargeback; legit costs 0
    cost_approve = float(missed_fraud_cost_per_tx[act_approve & is_fraud].sum())

    # 2. Step-up costs: UX friction on all + unrecovered fraud + legit drop-off friction
    cost_step_up = float(
        act_step_up.sum() * step_up_friction
        + (1.0 - step_up_catch) * missed_fraud_cost_per_tx[act_step_up & is_fraud].sum()
        + (act_step_up & is_legit).sum() * step_up_abandon * block_friction
    )

    # 3. Manual review costs: analyst time on all + tiny residual missed fraud
    cost_review = float(
        act_review.sum() * review_unit_cost
        + (1.0 - review_catch) * missed_fraud_cost_per_tx[act_review & is_fraud].sum()
    )

    # 4. Block costs: legitimate customer friction + churn LTV loss (fraud loss = 0)
    cost_block = float((act_block & is_legit).sum() * false_block_unit_cost)

    total_cost = cost_approve + cost_step_up + cost_review + cost_block
    n = max(1, len(y_true))
    total_fraud = max(1, int(is_fraud.sum()))

    # Effective fraud prevented across step-up, review, and hard block
    caught_fraud = (
        step_up_catch * float((act_step_up & is_fraud).sum())
        + review_catch * float((act_review & is_fraud).sum())
        + 1.0 * float((act_block & is_fraud).sum())
    )

    return {
        "total_cost_inr": round(total_cost, 2),
        "avg_cost_per_tx_inr": round(total_cost / n, 4),
        "approve_rate": round(float(act_approve.mean()), 5),
        "step_up_rate": round(float(act_step_up.mean()), 5),
        "review_rate": round(float(act_review.mean()), 5),
        "block_rate": round(float(act_block.mean()), 5),
        "fraud_recall_caught": round(caught_fraud / total_fraud, 5),
    }


def optimize_cost_thresholds(
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts: np.ndarray,
    cost_config_path: str = "configs/cost.yaml",
) -> ThresholdOptimizationResult:
    """
    Search over candidate (t_low, t_mid, t_high) triples to globally minimize expected INR cost.
    """
    cfg = load_yaml(cost_config_path)
    gs = cfg["grid_search"]
    min_gap = float(gs.get("min_gap", 0.05))

    low_grid = np.linspace(*gs["t_low_range"])
    mid_grid = np.linspace(*gs["t_mid_range"])
    high_grid = np.linspace(*gs["t_high_range"])

    best_cost = float("inf")
    best_tuple = (0.08, 0.34, 0.72)
    best_stats: dict[str, float] = {}

    for t_low in low_grid:
        for t_mid in mid_grid:
            if t_mid < t_low + min_gap:
                continue
            for t_high in high_grid:
                if t_high < t_mid + min_gap:
                    continue
                stats = compute_portfolio_inr_cost(
                    y_true=y_true,
                    probs=probs,
                    amounts=amounts,
                    t_low=float(t_low),
                    t_mid=float(t_mid),
                    t_high=float(t_high),
                    cost_cfg=cfg,
                )
                if stats["total_cost_inr"] < best_cost:
                    best_cost = stats["total_cost_inr"]
                    best_tuple = (round(float(t_low), 4), round(float(t_mid), 4), round(float(t_high), 4))
                    best_stats = stats

    if not best_stats:
        best_stats = compute_portfolio_inr_cost(
            y_true, probs, amounts, best_tuple[0], best_tuple[1], best_tuple[2], cfg
        )

    return ThresholdOptimizationResult(
        t_low=best_tuple[0],
        t_mid=best_tuple[1],
        t_high=best_tuple[2],
        total_cost_inr=best_stats["total_cost_inr"],
        avg_cost_per_tx_inr=best_stats["avg_cost_per_tx_inr"],
        approve_rate=best_stats["approve_rate"],
        step_up_rate=best_stats["step_up_rate"],
        review_rate=best_stats["review_rate"],
        block_rate=best_stats["block_rate"],
        fraud_recall_caught=best_stats["fraud_recall_caught"],
    )