"""Offline unit tests for AWS configuration and backend Protocol interfaces."""

from pathlib import Path

import pytest

from database.sqlite_store import ModerationHistoryStore
from models.classifier import LocalImageModeratorModel
from services.interfaces import (
    HistoryStoreProtocol,
    ImageClassifierProtocol,
    ModerationServiceProtocol,
    RemotePreviewProtocol,
)
from services.moderation_service import ImageModerationService
from utils.aws_config import (
    AWSConfig,
    create_boto3_session,
    get_moderation_backend,
    is_aws_configured,
    load_aws_config,
    with_backend_mode,
)


def test_default_backend_is_local(monkeypatch) -> None:
    monkeypatch.delenv("MODERATION_BACKEND", raising=False)
    monkeypatch.delenv("AWS_S3_BUCKET", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    monkeypatch.delenv("AWS_ATHENA_TABLE", raising=False)

    assert get_moderation_backend() == "local"
    cfg = load_aws_config()
    assert isinstance(cfg, AWSConfig)
    assert cfg.backend == "local"
    assert cfg.region == "ap-south-1"
    assert cfg.athena_database == "image_moderation_db"
    assert cfg.athena_table == "moderation_results"
    assert cfg.s3_uploads_prefix == "uploads/"
    assert cfg.s3_results_prefix == "results/"
    assert cfg.athena_results_prefix == "athena-results/"

    ready, missing = is_aws_configured(cfg)
    assert ready is False
    assert "AWS_S3_BUCKET" in missing

    switched = with_backend_mode(cfg, "aws")
    assert switched.backend == "aws"
    assert cfg.backend == "local"  # Original frozen config stays unchanged


def test_aws_config_reads_env_vars_and_normalizes_prefixes(monkeypatch) -> None:
    monkeypatch.setenv("MODERATION_BACKEND", "aws")
    monkeypatch.setenv("AWS_REGION", "ap-south-1")
    monkeypatch.setenv("AWS_S3_BUCKET", "college-moderation-demo")
    monkeypatch.setenv("AWS_S3_UPLOADS_PREFIX", "/incoming")
    monkeypatch.setenv("AWS_S3_RESULTS_PREFIX", "outputs")
    monkeypatch.setenv("AWS_ATHENA_DATABASE", "mod_db")
    monkeypatch.setenv("AWS_ATHENA_TABLE", "mod_records")
    monkeypatch.setenv("AWS_REKOGNITION_MIN_CONFIDENCE", "65.5")

    cfg = load_aws_config()
    assert cfg.backend == "aws"
    assert cfg.region == "ap-south-1"
    assert cfg.s3_bucket == "college-moderation-demo"
    assert cfg.s3_uploads_prefix == "incoming/"
    assert cfg.s3_results_prefix == "outputs/"
    assert cfg.rekognition_min_confidence == 65.5

    ready, missing = is_aws_configured(cfg)
    assert ready is True
    assert missing == []


def test_aws_config_rejects_invalid_values(monkeypatch) -> None:
    monkeypatch.setenv("MODERATION_BACKEND", "azure")
    with pytest.raises(ValueError):
        load_aws_config()

    monkeypatch.setenv("MODERATION_BACKEND", "local")
    monkeypatch.setenv("AWS_REKOGNITION_MIN_CONFIDENCE", "150")
    with pytest.raises(ValueError):
        load_aws_config()


def test_create_boto3_session_builds_offline_session_without_network(monkeypatch) -> None:
    boto3 = pytest.importorskip("boto3", reason="Optional boto3 dependency not installed")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    cfg = AWSConfig(backend="local", region="us-west-2")
    session = create_boto3_session(cfg)
    assert isinstance(session, boto3.Session)
    assert session.region_name == "us-west-2"


def test_local_implementations_satisfy_backend_protocols(tmp_path: Path) -> None:
    store = ModerationHistoryStore(tmp_path / "proto_test.db")
    model = LocalImageModeratorModel(allow_download=False)
    service = ImageModerationService(model=model)

    assert isinstance(store, HistoryStoreProtocol)
    assert isinstance(model, ImageClassifierProtocol)
    assert isinstance(service, ModerationServiceProtocol)
    assert not isinstance(service, RemotePreviewProtocol)

    boto3 = pytest.importorskip("boto3", reason="Optional boto3 dependency not installed")
    del boto3
    from services.aws_moderation_service import AWSModerationService

    aws_service = AWSModerationService(
        AWSConfig(backend="aws", region="ap-south-1", s3_bucket="image-moderation-pipeline-2026-unique")
    )
    assert isinstance(aws_service, ModerationServiceProtocol)
    assert isinstance(aws_service, RemotePreviewProtocol)


def test_local_mode_works_without_aws_config_or_boto3(monkeypatch, tmp_path: Path) -> None:
    import sys

    from services.backend_factory import build_backend

    monkeypatch.delenv("MODERATION_BACKEND", raising=False)
    monkeypatch.delenv("AWS_S3_BUCKET", raising=False)
    monkeypatch.setitem(sys.modules, "boto3", None)
    monkeypatch.setitem(sys.modules, "botocore", None)

    bundle = build_backend(local_model_loader=lambda: None, db_path=tmp_path / "offline_local.db")
    assert bundle.mode == "local"
    assert isinstance(bundle.store, HistoryStoreProtocol)
