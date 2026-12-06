from __future__ import annotations

import hashlib
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from risklens.data.schema import FORBIDDEN_LEAKY_COLUMNS
from risklens.utils.config import get_settings, load_yaml, resolve_path
from risklens.utils.logging import get_logger

logger = get_logger(__name__)


def hash_identifier(raw_value: str, salt: str) -> str:
    """Create a deterministic, privacy-preserving pseudonymous entity identifier."""
    digest = hashlib.blake2b(f"{salt}:{raw_value}".encode("utf-8"), digest_size=10).hexdigest()
    return f"ent_{digest}"


def build_ieee_proxy_entity_id(df: pd.DataFrame, salt: str) -> pd.Series:
    """
    Construct a deterministic proxy entity ID for IEEE-CIS (which lacks an explicit user_id)
    using card1 + addr1 + implied account creation day offset (tx_day - D1).
    """
    card1 = df["card1"].fillna(-1).astype(int).astype(str)
    addr1 = df["addr1"].fillna(-1).astype(int).astype(str)
    tx_day = np.floor(df["TransactionDT"].fillna(0) / 86400.0)
    d1_offset = np.floor(df["D1"].fillna(0))
    origin_day_bucket = ((tx_day - d1_offset) // 30).astype(int).astype(str)
    raw_key = card1 + "_" + addr1 + "_" + origin_day_bucket
    return raw_key.map(lambda v: hash_identifier(v, salt))


def download_from_kaggle_if_configured(cfg: dict) -> None:
    """Download IEEE-CIS and PaySim archives via Kaggle API when credentials are present."""
    if not (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")):
        logger.info("Kaggle credentials not set; checking local raw directories.")
        return

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    ieee_dir = resolve_path(cfg["datasets"]["ieee_cis"]["raw_dir"])
    ieee_dir.mkdir(parents=True, exist_ok=True)
    if not (ieee_dir / "train_transaction.csv").exists():
        logger.info("Downloading IEEE-CIS dataset from Kaggle...")
        api.competition_download_files(
            cfg["datasets"]["ieee_cis"]["kaggle_competition"],
            path=str(ieee_dir),
            quiet=True,
        )
        for zip_file in ieee_dir.glob("*.zip"):
            with zipfile.ZipFile(zip_file, "r") as zf:
                zf.extractall(ieee_dir)

    paysim_dir = resolve_path(cfg["datasets"]["paysim"]["raw_dir"])
    paysim_dir.mkdir(parents=True, exist_ok=True)
    if not list(paysim_dir.glob("*.csv")):
        logger.info("Downloading PaySim dataset from Kaggle...")
        api.dataset_download_files(
            cfg["datasets"]["paysim"]["kaggle_dataset"],
            path=str(paysim_dir),
            unzip=True,
            quiet=True,
        )


def load_ieee_cis(cfg: dict, salt: str, max_rows: int | None = None) -> pd.DataFrame | None:
    """Load and normalize IEEE-CIS Fraud Detection into the unified RiskLens schema."""
    ieee_cfg = cfg["datasets"]["ieee_cis"]
    raw_dir = resolve_path(ieee_cfg["raw_dir"])
    tx_path = raw_dir / ieee_cfg["train_transaction_file"]
    id_path = raw_dir / ieee_cfg["train_identity_file"]

    if not tx_path.exists():
        return None

    usecols_tx = [
        "TransactionID",
        "isFraud",
        "TransactionDT",
        "TransactionAmt",
        "ProductCD",
        "card1",
        "card4",
        "card6",
        "addr1",
        "P_emaildomain",
        "R_emaildomain",
        "D1",
    ]
    tx_df = pd.read_csv(tx_path, usecols=lambda c: c in usecols_tx, nrows=max_rows)
    if id_path.exists():
        id_df = pd.read_csv(
            id_path, usecols=lambda c: c in {"TransactionID", "DeviceType", "DeviceInfo"}
        )
        df = tx_df.merge(id_df, on="TransactionID", how="left")
    else:
        df = tx_df.copy()
        df["DeviceType"] = "unknown"
        df["DeviceInfo"] = "unknown"

    epoch = datetime.fromisoformat(
        ieee_cfg["reference_epoch_iso"].replace("Z", "+00:00")
    ).timestamp()
    inr_rate = float(cfg["unified_schema"]["inr_conversion_rate"])

    sender_ids = build_ieee_proxy_entity_id(df, salt)
    receiver_raw = (
        df["ProductCD"].fillna("W").astype(str)
        + "_"
        + df["R_emaildomain"].fillna("merchant_unknown").astype(str)
    )
    receiver_ids = receiver_raw.map(lambda v: hash_identifier(v, salt))
    device_raw = (
        df["DeviceType"].fillna("unknown").astype(str)
        + "_"
        + df["DeviceInfo"].fillna("unknown").astype(str)
    )
    device_ids = device_raw.map(lambda v: f"dev_{hash_identifier(v, salt)[4:]}")

    unified = pd.DataFrame(
        {
            "transaction_id": "ieee_" + df["TransactionID"].astype(str),
            "timestamp": epoch + df["TransactionDT"].astype(float),
            "sender_id": sender_ids,
            "receiver_id": receiver_ids,
            "amount": (df["TransactionAmt"].astype(float) * inr_rate).clip(lower=1.0),
            "transaction_type": df["ProductCD"].fillna("W").astype(str),
            "device_id": device_ids,
            "device_type": df["DeviceType"].fillna("unknown").str.lower().astype(str),
            "channel": np.where(
                df["DeviceType"].fillna("").str.lower() == "mobile", "upi_app", "web_checkout"
            ),
            "product_cd": df["ProductCD"].fillna("W").astype(str),
            "card_type": df["card4"].fillna("unknown").str.lower().astype(str),
            "card_category": df["card6"].fillna("unknown").str.lower().astype(str),
            "email_domain_p": df["P_emaildomain"].fillna("unknown").str.lower().astype(str),
            "email_domain_r": df["R_emaildomain"].fillna("unknown").str.lower().astype(str),
            "source_dataset": "ieee_cis",
            "is_fraud": df["isFraud"].astype(int),
        }
    )
    return unified


def load_paysim(cfg: dict, salt: str, max_rows: int | None = 350_000) -> pd.DataFrame | None:
    """Load PaySim mobile-money graph transactions and drop leaky balance columns."""
    ps_cfg = cfg["datasets"]["paysim"]
    raw_dir = resolve_path(ps_cfg["raw_dir"])
    csv_files = list(raw_dir.glob("*.csv"))
    if not csv_files:
        return None

    df = pd.read_csv(csv_files[0], nrows=max_rows)
    drop_cols = [c for c in FORBIDDEN_LEAKY_COLUMNS if c in df.columns]
    df = df.drop(columns=drop_cols)

    # Filter to fraud-eligible mobile money rails (TRANSFER & CASH_OUT) plus stratified sample of others
    eligible_mask = df["type"].isin(ps_cfg["fraud_eligible_types"])
    df_eligible = df[eligible_mask]
    df_other = df[~eligible_mask].sample(frac=0.15, random_state=42)
    df = pd.concat([df_eligible, df_other], ignore_index=True)

    # Align PaySim 744 hourly steps onto realistic epoch timestamps
    base_epoch = datetime(2017, 12, 1, tzinfo=timezone.utc).timestamp()
    rng = np.random.default_rng(42)
    jitter_seconds = rng.uniform(0, 3599, size=len(df))
    timestamps = base_epoch + (df["step"].astype(float) * 3600.0) + jitter_seconds

    sender_ids = df["nameOrig"].astype(str).map(lambda v: hash_identifier(v, salt))
    receiver_ids = df["nameDest"].astype(str).map(lambda v: hash_identifier(v, salt))
    # Deterministic device binding per sender with realistic occasional device rotation
    device_seed = df["nameOrig"].astype(str) + "_" + (df["step"] // 240).astype(str)
    device_ids = device_seed.map(lambda v: f"dev_{hash_identifier(v, salt)[4:]}")

    unified = pd.DataFrame(
        {
            "transaction_id": "ps_" + df.index.astype(str),
            "timestamp": timestamps,
            "sender_id": sender_ids,
            "receiver_id": receiver_ids,
            "amount": df["amount"].astype(float).clip(lower=1.0),
            "transaction_type": df["type"].astype(str),
            "device_id": device_ids,
            "device_type": "mobile",
            "channel": np.where(df["type"] == "TRANSFER", "upi_p2p", "upi_cashout"),
            "product_cd": df["type"].astype(str),
            "card_type": "upi_vpa",
            "card_category": "debit",
            "email_domain_p": "upi.handle",
            "email_domain_r": np.where(
                df["nameDest"].str.startswith("M"), "merchant.upi", "peer.upi"
            ),
            "source_dataset": "paysim",
            "is_fraud": df["isFraud"].astype(int),
        }
    )
    return unified


def generate_realistic_upi_corpus(n_rows: int = 80_000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a high-fidelity, non-trivial temporal UPI corpus modeled after IEEE-CIS + PaySim
    distributions when raw Kaggle CSVs have not yet been downloaded locally.
    """
    rng = np.random.default_rng(seed)
    n_entities = max(2_500, n_rows // 18)
    n_receivers = max(1_200, n_rows // 35)
    n_devices = max(2_800, n_rows // 16)

    entities = np.array([f"ent_{i:06d}" for i in range(n_entities)])
    receivers = np.array([f"rcv_{i:06d}" for i in range(n_receivers)])
    devices = np.array([f"dev_{i:06d}" for i in range(n_devices)])

    # Assign each entity a primary device, home amount baseline, and mule-ring affinity
    entity_primary_dev = devices[rng.integers(0, n_devices, size=n_entities)]
    entity_base_amt = np.exp(rng.normal(loc=6.8, scale=1.1, size=n_entities))
    mule_entities = set(rng.choice(n_entities, size=max(35, n_entities // 45), replace=False))
    shared_mule_devices = rng.choice(devices, size=18, replace=False)
    shared_mule_receivers = rng.choice(receivers, size=14, replace=False)

    # 90-day realistic diurnal transaction stream
    start_ts = datetime(2026, 7, 1, tzinfo=timezone.utc).timestamp()
    span_seconds = 90 * 86400.0
    raw_offsets = np.sort(rng.uniform(0, span_seconds, size=n_rows))
    timestamps = start_ts + raw_offsets

    sender_idx = rng.zipf(1.35, size=n_rows) % n_entities
    is_mule = np.array([idx in mule_entities for idx in sender_idx])

    # Fraud bursts: velocity spikes + late-night high amounts + shared mule devices/receivers
    hours = ((timestamps % 86400) // 3600).astype(int)
    is_night = (hours >= 0) & (hours <= 4)

    tx_types = rng.choice(
        ["TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT"],
        size=n_rows,
        p=[0.42, 0.23, 0.28, 0.07],
    )
    eligible_rail = np.isin(tx_types, ["TRANSFER", "CASH_OUT"])

    amounts = entity_base_amt[sender_idx] * rng.lognormal(mean=0.0, sigma=0.55, size=n_rows)
    amounts = np.clip(amounts, 10.0, 250_000.0)

    # Inject coordinated fraud bursts
    fraud_logit = (
        -4.6
        + 1.8 * is_mule.astype(float)
        + 1.1 * is_night.astype(float)
        + 1.3 * eligible_rail.astype(float)
        + 0.85 * (amounts > 25_000.0).astype(float)
    )
    fraud_prob = 1.0 / (1.0 + np.exp(-fraud_logit))
    is_fraud = (rng.uniform(0, 1, size=n_rows) < fraud_prob) & eligible_rail
    is_fraud_int = is_fraud.astype(int)

    # Fraudsters exhibit elevated amounts, new/shared devices, and mule receivers
    amounts = np.where(is_fraud, amounts * rng.uniform(2.2, 5.5, size=n_rows), amounts)
    dev_ids = entity_primary_dev[sender_idx].copy()
    rcv_ids = receivers[rng.integers(0, n_receivers, size=n_rows)]

    fraud_indices = np.where(is_fraud)[0]
    if len(fraud_indices) > 0:
        dev_ids[fraud_indices] = rng.choice(shared_mule_devices, size=len(fraud_indices))
        rcv_ids[fraud_indices] = rng.choice(shared_mule_receivers, size=len(fraud_indices))
        # Create rapid velocity bursts by clustering fraud timestamps close to prior events
        for idx in fraud_indices:
            if idx > 0:
                timestamps[idx] = timestamps[idx - 1] + rng.uniform(5.0, 180.0)

    order = np.argsort(timestamps, kind="mergesort")
    timestamps = timestamps[order]
    sender_idx = sender_idx[order]
    amounts = np.round(amounts[order], 2)
    tx_types = tx_types[order]
    dev_ids = dev_ids[order]
    rcv_ids = rcv_ids[order]
    is_fraud_int = is_fraud_int[order]

    device_types = rng.choice(["mobile", "desktop", "tablet"], size=n_rows, p=[0.78, 0.19, 0.03])
    channels = np.where(device_types == "mobile", "upi_app", "web_checkout")
    email_p = rng.choice(
        ["gmail.com", "yahoo.com", "outlook.com", "icloud.com", "proton.me"],
        size=n_rows,
        p=[0.62, 0.14, 0.12, 0.08, 0.04],
    )
    email_r = np.where(
        tx_types == "PAYMENT",
        "merchant.upi",
        rng.choice(["gmail.com", "peer.upi", "yahoo.com"], size=n_rows),
    )

    return pd.DataFrame(
        {
            "transaction_id": [f"tx_{i:08d}" for i in range(n_rows)],
            "timestamp": timestamps,
            "sender_id": entities[sender_idx],
            "receiver_id": rcv_ids,
            "amount": amounts,
            "transaction_type": tx_types,
            "device_id": dev_ids,
            "device_type": device_types,
            "channel": channels,
            "product_cd": tx_types,
            "card_type": rng.choice(["upi_vpa", "rupay", "visa", "mastercard"], size=n_rows),
            "card_category": rng.choice(["debit", "credit"], size=n_rows, p=[0.82, 0.18]),
            "email_domain_p": email_p,
            "email_domain_r": email_r,
            "source_dataset": "synthetic",
            "is_fraud": is_fraud_int,
        }
    )


def ingest_raw_datasets(config_path: str = "configs/data.yaml") -> pd.DataFrame:
    """Ingest available real datasets (IEEE-CIS + PaySim) or fallback corpus into unified frame."""
    cfg = load_yaml(config_path)
    settings = get_settings()
    download_from_kaggle_if_configured(cfg)

    frames: list[pd.DataFrame] = []
    ieee_df = load_ieee_cis(cfg, settings.entity_hash_salt)
    if ieee_df is not None and len(ieee_df) > 0:
        logger.info(f"Loaded IEEE-CIS rows: {len(ieee_df):,}")
        frames.append(ieee_df)

    paysim_df = load_paysim(cfg, settings.entity_hash_salt)
    if paysim_df is not None and len(paysim_df) > 0:
        logger.info(f"Loaded PaySim rows: {len(paysim_df):,}")
        frames.append(paysim_df)

    if not frames:
        if not cfg["unified_schema"].get("fallback_synthetic_if_missing_kaggle", True):
            raise FileNotFoundError("Raw Kaggle files missing and synthetic fallback disabled.")
        logger.warning(
            "Raw IEEE-CIS / PaySim files not found in data/raw/. Generating realistic temporal UPI corpus."
        )
        frames.append(generate_realistic_upi_corpus(n_rows=80_000, seed=42))

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(
        drop=True
    )
    logger.info(
        f"Unified dataset assembled: {len(combined):,} rows | fraud_rate={combined['is_fraud'].mean():.4%}"
    )
    return combined


if __name__ == "__main__":
    df_ingested = ingest_raw_datasets()
    out_path = resolve_path("data/raw/unified_raw.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_ingested.to_parquet(out_path, engine="pyarrow", index=False)
    logger.info(f"Saved raw unified parquet to {out_path}")