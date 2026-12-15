from __future__ import annotations

from risklens.features.online_store import RedisFeatureStore
from risklens.features.pipeline import load_feature_pipeline
from risklens.utils.io import read_parquet
from risklens.utils.logging import get_logger

logger = get_logger(__name__)


def seed_redis_from_validation(limit: int = 2000) -> None:
    store = RedisFeatureStore()
    if not store.ping():
        raise RuntimeError("Redis is not reachable; start Redis before seeding.")
    pipeline = load_feature_pipeline()
    val_df = read_parquet("data/interim/val_raw.parquet").tail(limit)

    for _, row in val_df.iterrows():
        pipeline.transform_online(row.to_dict(), store=store, update_store=True)

    logger.info(f"Seeded Redis online entity state with {len(val_df):,} warm historical transactions.")


if __name__ == "__main__":
    seed_redis_from_validation()