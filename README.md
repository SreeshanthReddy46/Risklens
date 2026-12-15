# RiskLens: End-to-End Real-Time UPI Fraud Detection & Decisioning System

RiskLens scores UPI/mobile-money transactions in real time (< 50 ms p95), routes them into **Approve**, **Step-Up**, **Manual Review**, or **Block** by minimizing expected **Rupee (INR) loss**, explains every decision with **TreeSHAP + LLM narratives**, and monitors itself for **PSI drift** and **delayed-label decay**.

## Quickstart

```bash
# 1. Install dependencies
make setup

# 2. Run full offline pipeline (validate -> purged split -> features -> 8-layer train -> evaluate)
bash scripts/bootstrap.sh

# 3. Run unit, leakage, parity, API, and latency tests
make test
make loadtest

# 4. Launch full stack (FastAPI, Redis, Postgres, MLflow, Monitor, React Dashboard)
make up