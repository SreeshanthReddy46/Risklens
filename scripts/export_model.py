from __future__ import annotations

import json

from risklens.training.train import ChampionModelBundle
from risklens.utils.io import load_joblib, write_json


def export_champion_manifest() -> None:
    bundle: ChampionModelBundle = load_joblib("models/champion_bundle.joblib")
    manifest = {
        "model_version": bundle.model_version,
        "trained_at_iso": bundle.trained_at_iso,
        "num_features": len(bundle.feature_columns),
        "thresholds": {
            "t_low": bundle.thresholds.t_low,
            "t_mid": bundle.thresholds.t_mid,
            "t_high": bundle.thresholds.t_high,
        },
        "val_metrics": bundle.val_metrics,
    }
    write_json(manifest, "models/champion_manifest.json")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    export_champion_manifest()