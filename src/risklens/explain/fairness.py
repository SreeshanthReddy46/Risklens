from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from risklens.utils.config import resolve_path
from risklens.utils.io import write_json


def evaluate_slice_fairness(
    df: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    t_mid: float,
    t_high: float,
    slice_col: str = "channel",
) -> dict[str, Any]:
    """
    Audit false-positive block/review rates and true-positive recall parity across
    payment channels / cohorts to ensure automated decisions do not disproportionately
    penalize legitimate users on specific rails.
    """
    if slice_col not in df.columns:
        return {"slice_column": slice_col, "groups": [], "max_fpr_disparity": 0.0}

    flagged = probs >= t_mid
    blocked = probs >= t_high
    groups: list[dict[str, Any]] = []

    for group_val, idx in df.groupby(slice_col, observed=False).groups.items():
        mask = np.asarray(idx, dtype=np.int64)
        if len(mask) < 20:
            continue
        yt = y_true[mask]
        legit_mask = yt == 0
        fraud_mask = yt == 1

        fpr_flag = float(flagged[mask][legit_mask].mean()) if legit_mask.sum() > 0 else 0.0
        fpr_block = float(blocked[mask][legit_mask].mean()) if legit_mask.sum() > 0 else 0.0
        tpr_flag = float(flagged[mask][fraud_mask].mean()) if fraud_mask.sum() > 0 else 0.0

        groups.append(
            {
                "group": str(group_val),
                "total_tx": int(len(mask)),
                "fraud_rate": round(float(yt.mean()), 5),
                "legit_stepup_or_review_fpr": round(fpr_flag, 5),
                "legit_hard_block_fpr": round(fpr_block, 5),
                "fraud_recall_at_review": round(tpr_flag, 5),
            }
        )

    fprs = [g["legit_stepup_or_review_fpr"] for g in groups]
    disparity = round(float(max(fprs) - min(fprs)), 5) if len(fprs) >= 2 else 0.0
    return {
        "slice_column": slice_col,
        "groups": groups,
        "max_fpr_disparity": disparity,
        "passes_5pct_parity_check": disparity <= 0.05,
    }


def write_fairness_markdown(report: dict[str, Any], out_path: str = "reports/fairness.md") -> None:
    write_json(report, "reports/fairness.json")
    lines = [
        "# RiskLens Slice-Based Fairness & False-Positive Parity Report",
        "",
        f"- **Slice Dimension:** `{report['slice_column']}`",
        f"- **Max Legitimate Friction/Review FPR Disparity:** `{report['max_fpr_disparity']:.4%}`",
        f"- **Parity Status (<= 5.0% threshold):** `{'PASS' if report['passes_5pct_parity_check'] else 'REVIEW_NEEDED'}`",
        "",
        "| Cohort / Rail | Transactions | Fraud Rate | Legit Review FPR | Legit Hard-Block FPR | Fraud Recall |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for g in report.get("groups", []):
        lines.append(
            f"| `{g['group']}` | {g['total_tx']:,} | {g['fraud_rate']:.3%} | "
            f"{g['legit_stepup_or_review_fpr']:.3%} | {g['legit_hard_block_fpr']:.3%} | "
            f"{g['fraud_recall_at_review']:.3%} |"
        )
    resolved = resolve_path(out_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text("\n".join(lines) + "\n", encoding="utf-8")