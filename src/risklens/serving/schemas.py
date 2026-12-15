from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DecisionAction = Literal["approve", "step_up", "review", "block"]


class ScoreRequest(BaseModel):
    transaction_id: str = Field(..., min_length=1, max_length=128)
    timestamp: float = Field(..., gt=0)
    sender_id: str = Field(..., min_length=1, max_length=128)
    receiver_id: str = Field(..., min_length=1, max_length=128)
    amount: float = Field(..., gt=0, le=1e9)
    transaction_type: str = Field(default="TRANSFER")
    device_id: str = Field(..., min_length=1, max_length=128)
    channel: str = Field(default="upi_app")
    device_type: str = Field(default="mobile")
    product_cd: str | None = Field(default=None)
    card_type: str = Field(default="upi_vpa")
    card_category: str = Field(default="debit")
    email_domain_p: str = Field(default="upi.handle")
    email_domain_r: str = Field(default="peer.upi")


class ReasonCodeOut(BaseModel):
    code: str
    feature: str
    description: str
    direction: Literal["increases_risk", "decreases_risk"]
    weight: float
    feature_value: float


class ScoreResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    action: DecisionAction
    reason_codes: list[ReasonCodeOut]
    model_version: str
    degraded: bool
    latency_ms: float


class CaseLabelRequest(BaseModel):
    label: Literal[0, 1]
    analyst_id: str = Field(default="analyst_1", max_length=64)
    notes: str = Field(default="", max_length=500)


class ThresholdSimulationRequest(BaseModel):
    t_low: float = Field(..., ge=0.001, le=0.95)
    t_mid: float = Field(..., ge=0.002, le=0.98)
    t_high: float = Field(..., ge=0.003, le=0.999)


class ThresholdSimulationResponse(BaseModel):
    t_low: float
    t_mid: float
    t_high: float
    sample_size: int
    total_cost_inr: float
    avg_cost_per_tx_inr: float
    approve_rate: float
    step_up_rate: float
    review_rate: float
    block_rate: float
    fraud_recall_caught: float
    model_info: dict[str, Any] = Field(default_factory=dict)