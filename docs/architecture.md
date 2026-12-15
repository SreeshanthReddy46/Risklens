# RiskLens System Architecture

## Offline Batch Pipeline (DVC)
`validate (Pandera)` → `purged_time_split (7d gap)` → `FeaturePipeline (fit on train)` → `8-Layer Training + Optuna` → `Isotonic Calibration + INR Cost Threshold Optimizer` → `MLflow + Champion Bundle`

## Online Real-Time Scoring (< 50 ms p95)
1. **FastAPI (`/v1/score`):** Validates payload via Pydantic.
2. **RedisFeatureStore:** Fetches rolling velocity windows (`1h`, `24h`, `7d`), entity stats, graph counters, and sequence history in one pipeline call (falls back to cold-start features if unavailable).
3. **Shared FeaturePipeline:** Executes the exact same mathematical feature functions used offline.
4. **Ensemble + Calibration + CostDecisionEngine:** Emits calibrated probability, action, and top-5 TreeSHAP reason codes.
5. **Async Postgres & SSE:** Persists prediction logs and streams live events to the React dashboard off the critical path.