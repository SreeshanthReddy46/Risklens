from __future__ import annotations

from typing import Any

import httpx

from risklens.utils.config import get_settings
from risklens.utils.logging import get_logger

logger = get_logger(__name__)


def deterministic_template_explanation(
    transaction_id: str,
    amount: float,
    fraud_probability: float,
    action: str,
    reason_codes: list[dict[str, Any]],
) -> str:
    """
    Zero-dependency deterministic narrative fallback used whenever Claude/Ollama is
    offline or exceeds latency bounds. Never makes or alters decisions.
    """
    risk_drivers = [r for r in reason_codes if r.get("direction") == "increases_risk"][:3]
    mitigating = [r for r in reason_codes if r.get("direction") == "decreases_risk"][:2]

    driver_text = (
        "; ".join(
            f"{r['description']} (value={r['feature_value']}, SHAP={r['weight']:+.3f})"
            for r in risk_drivers
        )
        if risk_drivers
        else "no acute risk spikes detected"
    )
    mitigating_text = (
        "; ".join(f"{r['description']} (SHAP={r['weight']:+.3f})" for r in mitigating)
        if mitigating
        else "none"
    )

    return (
        f"Transaction {transaction_id} for INR {amount:,.2f} received a calibrated fraud "
        f"probability of {fraud_probability:.1%} and was routed to '{action.upper()}' by the "
        f"cost-optimized decision engine. Primary upward risk drivers: {driver_text}. "
        f"Offsetting legitimate signals: {mitigating_text}."
    )


class DecisionNarrator:
    """
    Swappable LLM explanation interface supporting Ollama, Anthropic Claude, and
    deterministic template fallback. Strictly bound by Rule 2.4: explains decisions,
    never makes or overrides them.
    """

    def __init__(self) -> None:
        self.settings = get_settings()

    def explain(
        self,
        transaction_id: str,
        amount: float,
        fraud_probability: float,
        action: str,
        reason_codes: list[dict[str, Any]],
    ) -> tuple[str, str]:
        """Return (explanation_text, provider_used)."""
        provider = self.settings.llm_provider.lower().strip()
        fallback = deterministic_template_explanation(
            transaction_id, amount, fraud_probability, action, reason_codes
        )

        if provider == "template":
            return fallback, "deterministic_template"

        prompt = (
            "You are a financial fraud analyst assistant. Summarize the model's automated decision "
            "in 3 concise, objective sentences for an investigator. Do NOT recommend changing the action; "
            "only explain the evidence.\n"
            f"Transaction ID: {transaction_id}\n"
            f"Amount: INR {amount:,.2f}\n"
            f"Calibrated Fraud Probability: {fraud_probability:.2%}\n"
            f"Assigned Action: {action.upper()}\n"
            f"Top SHAP Reason Codes: {reason_codes[:5]}"
        )

        if provider == "ollama":
            try:
                with httpx.Client(timeout=4.0) as client:
                    resp = client.post(
                        f"{self.settings.ollama_base_url}/api/generate",
                        json={
                            "model": self.settings.ollama_model,
                            "prompt": prompt,
                            "stream": False,
                        },
                    )
                    resp.raise_for_status()
                    text = str(resp.json().get("response", "")).strip()
                    if text:
                        return text, f"ollama:{self.settings.ollama_model}"
            except Exception as exc:
                logger.warning(f"Ollama explainer unavailable, falling back to template: {exc}")
                return fallback, "deterministic_template_fallback"

        if provider == "anthropic" and self.settings.anthropic_api_key:
            try:
                import anthropic

                client = anthropic.Anthropic(api_key=self.settings.anthropic_api_key, timeout=5.0)
                msg = client.messages.create(
                    model=self.settings.anthropic_model,
                    max_tokens=220,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = "".join(
                    block.text for block in msg.content if hasattr(block, "text")
                ).strip()
                if text:
                    return text, f"anthropic:{self.settings.anthropic_model}"
            except Exception as exc:
                logger.warning(f"Anthropic explainer unavailable, falling back to template: {exc}")
                return fallback, "deterministic_template_fallback"

        return fallback, "deterministic_template"