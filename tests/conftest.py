from __future__ import annotations

from pathlib import Path

import fakeredis
import pandas as pd
import pytest

from risklens.data.download import generate_realistic_upi_corpus
from risklens.data.split import purged_time_split
from risklens.features.online_store import RedisFeatureStore
from risklens.features.pipeline import FeaturePipeline
from risklens.serving.predictor import RiskLensScoringService


@pytest.fixture(scope="session")
def sample_raw_df() -> pd.DataFrame:
    return generate_realistic_upi_corpus(n_rows=600, seed=42)


@pytest.fixture(scope="session")
def fitted_pipeline_and_splits(sample_raw_df: pd.DataFrame):
    splits = purged_time_split(
        sample_raw_df,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        purge_days=2.0,
    )
    pipeline = FeaturePipeline()
    train_f, val_f, test_f = pipeline.fit_transform_splits(
        splits.train, splits.val, splits.test
    )
    return pipeline, splits, train_f, val_f, test_f


@pytest.fixture
def fake_redis_store() -> RedisFeatureStore:
    server = fakeredis.FakeServer()
    client = fakeredis.FakeRedis(server=server, decode_responses=True)
    return RedisFeatureStore(redis_client=client)


@pytest.fixture
def api_service(tmp_path: Path, fake_redis_store: RedisFeatureStore) -> RiskLensScoringService:
    db_file = tmp_path / "test_risklens.db"
    service = RiskLensScoringService(
        redis_client=fake_redis_store.client,
        database_url=f"sqlite:///{db_file}",
    )
    return service