# ADR-002: Expected Rupee Cost Threshold Optimization
- **Decision:** Optimize `(t_low, t_mid, t_high)` directly on asymmetric INR financial loss rather than F1 or accuracy.
- **Rationale:** Missing a ₹50,000 fraud transfer costs orders of magnitude more than triggering an ₹18 OTP step-up challenge.