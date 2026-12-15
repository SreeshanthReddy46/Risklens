# RiskLens REST & SSE API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/v1/score` | Score single transaction and return decision + top-5 reason codes |
| `GET` | `/v1/stream` | Server-Sent Events (SSE) live transaction feed |
| `GET` | `/v1/cases` | List scored transactions filtered by action (`review`, `block`, `all`) |
| `GET` | `/v1/cases/{id}` | Full case detail with SHAP waterfall, LLM explanation, and entity subgraph |
| `POST` | `/v1/cases/{id}/label` | Submit analyst ground-truth feedback (`0` legit, `1` fraud) |
| `GET` | `/v1/model/info` | Active champion version, thresholds, and validation metrics |
| `POST` | `/v1/simulate/threshold` | Recompute INR portfolio cost and recall for candidate `(t_low, t_mid, t_high)` |
| `GET` | `/v1/health` | Dependency health and p50/p95/p99 latency percentiles |
| `GET` | `/v1/metrics` | Prometheus metrics scrape endpoint |