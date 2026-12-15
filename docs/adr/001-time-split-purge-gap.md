# ADR-001: Purged Chronological Splitting Over Random K-Fold
- **Decision:** Split data 70/15/15 chronologically with a 7-day purge gap.
- **Rationale:** Random splits leak overlapping rolling windows and multi-day chargeback sequences across train/test folds, artificially inflating PR-AUC.