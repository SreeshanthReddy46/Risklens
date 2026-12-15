from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from risklens.monitoring.alerts import emit_monitoring_alert
from risklens.monitoring.performance import evaluate_delayed_label_performance
from risklens.utils.config import load_yaml
from risklens.utils.io import read_parquet, write_json
from risklens.utils.logging import get_logger

logger = get_logger(__name__)


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """
    Compute Population Stability Index (PSI) between reference (training) and current
    production distributions using quantile-spaced reference breakpoints.
    """
    exp_clean = expected[np.isfinite(expected)]
    act_clean = actual[np.isfinite(actual)]
    if len(exp_clean) < 10 or len(act_clean) < 10:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    breakpoints = np.unique(np.quantile(exp_clean, quantiles))
    if len(breakpoints) < 3:
        return 0.0

    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    exp_counts, _ = np.histogram(exp_clean, bins=breakpoints)
    act_counts, _ = np.histogram(act_clean, bins=breakpoints)

    exp_pct = np.clip(exp_counts / max(1, len(exp_clean)), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(1, len(act_clean)), 1e-4, 1.0)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 5)


def run_drift_monitoring(drift_config_path: str = "configs/drift.yaml") -> dict[str, Any]:
    cfg = load_yaml(drift_config_path)
    psi_cfg = cfg["psi"]
    warn_th = float(psi_cfg["warning_threshold"])
    alert_th = float(psi_cfg["alert_threshold"])
    n_bins = int(psi_cfg.get("n_bins", 10))

    train_df = read_parquet("data/processed/train_features.parquet")
    test_df = read_parquet("data/processed/test_features.parquet")

    feature_psi: list[dict[str, Any]] = []
    drift_alerts: list[str] = []

    for feat in psi_cfg["monitored_features"]:
        if feat not in train_df.columns or feat not in test_df.columns:
            continue
        psi_val = compute_psi(
            train_df[feat].to_numpy(dtype=np.float64),
            test_df[feat].to_numpy(dtype=np.float64),
            n_bins=n_bins,
        )
        if psi_val >= alert_th:
            status = "alert"
            drift_alerts.append(f"Feature '{feat}' PSI={psi_val:.4f} >= {alert_th}")
        elif psi_val >= warn_th:
            status = "warning"
        else:
            status = "healthy"

        feature_psi.append({"feature": feat, "psi": psi_val, "status": status})

    perf_report = evaluate_delayed_label_performance(drift_config_path)
    if perf_report.get("alert_triggered"):
        drift_alerts.append(perf_report["alert_reason"])

    for msg in drift_alerts:
        emit_monitoring_alert(severity="CRITICAL", category="DRIFT_OR_DECAY", message=msg)

    report = {
        "checked_at_iso": datetime.now(timezone.utc).isoformat(),
        "feature_psi": feature_psi,
        "delayed_performance": perf_report,
        "alerts": drift_alerts,
        "retrain_recommended": len(drift_alerts) > 0,
    }
    write_json(report, "reports/drift_report.json")
    logger.info(
        f"Drift check complete | features_checked={len(feature_psi)} | alerts={len(drift_alerts)}"
    )
    return report


if __name__ == "__main__":
    run_drift_monitoring()