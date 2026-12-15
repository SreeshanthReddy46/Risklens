# ADR-003: Strict Separation Between LLM Narration and Risk Decisioning
- **Decision:** The LLM only translates structured TreeSHAP reason codes into analyst prose, backed by a deterministic template fallback.
- **Rationale:** Eliminates hallucinated decisions, bounds p95 scoring latency under 50 ms, and guarantees auditability.