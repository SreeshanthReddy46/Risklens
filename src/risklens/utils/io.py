from __future__ import annotations

import json
import pathlib as Path
from typing import Any

import joblib
import pandas as pd

from risklens.utils.config import resolve_path

def read_parquet(path: str | Path) -> pd.DataFrame:
    resolved = resolve_path(path)
    return pd.read_parquet(resolved, engine="pyarrow")

def write_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(resolved, engine="pyarrow", index=False)
    return resolved

def save_joblib(obj: Any, path: str | Path) -> Path:
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, resolved, compress=3)
    return resolved

def load_joblib(path: str | Path) -> Any:
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Artifacts not found: {resolved} ")
    return joblib.load(resolved)

def write_json(data: dict[str, Any], path: str | Path) -> Path:
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    return resolved
