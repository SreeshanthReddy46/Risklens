# Model Card — RiskLens Real-Time UPI Fraud Engine

## 1. Model Overview
- **Architecture:** 8-layer hybrid ensemble combining LightGBM, Isolation Forest, PyTorch Denoising Autoencoder, PyTorch Causal Sequence Transformer, and Structural Graph Risk Propagation, stacked via L2 Logistic Regression and calibrated with Isotonic Regression.
- **Decision Policy:** 4-tier cost-optimized routing (`approve`, `step_up`, `review`, `block`) minimizing expected INR loss (`configs/cost.yaml`).

## 2. Training & Evaluation Protocol
- **Datasets:** IEEE-CIS Fraud Detection (~590k tabular transactions) and PaySim (~6.36M mobile-money graph transactions; post-transaction balance columns removed to prevent simulator leakage).
- **Split Strategy:** Strict chronological split (70% train / 15% validation / 15% test) with a 7-day purge gap across boundaries.

## 3. Cost Assumptions (`configs/cost.yaml`)
- Missed fraud incurs 100% of transaction principal plus ₹450 chargeback handling fee.
- False block on legitimate user incurs ₹120 immediate friction plus expected churn LTV loss (`0.08 × ₹4,500`).
- Step-up OTP/PIN re-entry incurs ₹18 UX friction with 82% fraud interception.
- Manual review incurs 4.5 analyst minutes at ₹600/hour.

## 4. Ethical Guardrails & Limitations
- Raw PII (cards, addresses, device IDs) is salted and hashed (`BLAKE2b`).
- LLM narration (`Claude` / `Ollama` / deterministic template) only summarizes SHAP reason codes and never alters risk scores or actions.
- Delayed chargeback labels (14-day maturity window) mean recent drift alerts rely first on feature PSI before matured PR-AUC updates.