from __future__ import annotations

from risklens.serving.decision import CostDecisionEngine


def test_decision_engine_tiers_and_degraded_escalation() -> None:
    engine = CostDecisionEngine(
        {
            "thresholds": {"t_low": 0.10, "t_mid": 0.35, "t_high": 0.75},
            "degraded_policy": {
                "high_value_step_up_inr": 15000.0,
                "high_value_review_inr": 75000.0,
                "rule_fallback_block_inr": 150000.0,
            },
        }
    )

    assert engine.decide(0.03, amount=500.0, degraded=False) == "approve"
    assert engine.decide(0.18, amount=500.0, degraded=False) == "step_up"
    assert engine.decide(0.50, amount=500.0, degraded=False) == "review"
    assert engine.decide(0.85, amount=500.0, degraded=False) == "block"

    # Blueprint Sec 2.5: degraded Redis escalates high-value auto-approvals to step_up
    assert engine.decide(0.03, amount=25000.0, degraded=True) == "step_up"