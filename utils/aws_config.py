"""Optional AWS configuration loader using environment variables or IAM roles.

Local mode ('MODERATION_BACKEND=local') remains the default so the prototype runs
without AWS credentials, network calls, or cloud charges. Never hardcode AWS
access keys or secrets in source code.
"""

import os
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, List, Optional, Tuple

if TYPE_CHECKING:
    import boto3

VALID_BACKENDS = ("local", "aws")


def _normalize_prefix(prefix: str, default: str) -> str:
    clean = (prefix or default).strip().lstrip("/")
    return clean if clean.endswith("/") else f"{clean}/"


@dataclass(frozen=True)
class AWSConfig:
    """Configuration for optional AWS S3, Lambda, Rekognition, and Athena integration."""

    backend: str = "local"
    region: str = "ap-south-1"
    s3_bucket: str = ""
    s3_uploads_prefix: str = "uploads/"
    s3_results_prefix: str = "results/"
    athena_results_prefix: str = "athena-results/"
    athena_output_location: str = ""
    athena_database: str = "image_moderation_db"
    athena_table: str = "moderation_results"
    athena_workgroup: str = "primary"
    rekognition_min_confidence: float = 50.0
    profile_name: Optional[str] = None

    def __post_init__(self) -> None:
        if self.backend not in VALID_BACKENDS:
            raise ValueError(
                f"MODERATION_BACKEND must be one of {VALID_BACKENDS} (got '{self.backend}')."
            )
        if not (0.0 <= self.rekognition_min_confidence <= 100.0):
            raise ValueError(
                "AWS_REKOGNITION_MIN_CONFIDENCE must be between 0.0 and 100.0 "
                f"(got {self.rekognition_min_confidence})."
            )
        if self.athena_output_location and not self.athena_output_location.startswith("s3://"):
            raise ValueError(
                "AWS_ATHENA_OUTPUT_LOCATION must start with 's3://' "
                f"(got '{self.athena_output_location}')."
            )

    @property
    def resolved_athena_output_location(self) -> str:
        """Return explicit AWS_ATHENA_OUTPUT_LOCATION or s3://<bucket>/<prefix>."""
        if self.athena_output_location:
            return self.athena_output_location.rstrip("/") + "/"
        if self.s3_bucket:
            return f"s3://{self.s3_bucket}/{self.athena_results_prefix}"
        return ""


def get_moderation_backend() -> str:
    """Return active backend mode ('local' by default, or 'aws')."""
    backend = os.getenv("MODERATION_BACKEND", "local").strip().lower()
    if backend not in VALID_BACKENDS:
        raise ValueError(
            f"Unsupported MODERATION_BACKEND '{backend}'. Expected 'local' or 'aws'."
        )
    return backend


def load_aws_config() -> AWSConfig:
    """Load AWS settings from environment variables without making any AWS API calls."""
    backend = get_moderation_backend()
    region = (
        os.getenv("AWS_REGION")
        or os.getenv("AWS_DEFAULT_REGION")
        or "ap-south-1"
    ).strip()
    s3_bucket = os.getenv("AWS_S3_BUCKET", "").strip()
    s3_uploads_prefix = _normalize_prefix(
        os.getenv("AWS_S3_UPLOADS_PREFIX", "uploads/"),
        "uploads/",
    )
    s3_results_prefix = _normalize_prefix(
        os.getenv("AWS_S3_RESULTS_PREFIX", "results/"),
        "results/",
    )
    athena_results_prefix = _normalize_prefix(
        os.getenv("AWS_ATHENA_RESULTS_PREFIX", "athena-results/"),
        "athena-results/",
    )
    athena_output_location = os.getenv("AWS_ATHENA_OUTPUT_LOCATION", "").strip()
    athena_database = os.getenv("AWS_ATHENA_DATABASE", "image_moderation_db").strip()
    athena_table = os.getenv("AWS_ATHENA_TABLE", "moderation_results").strip()
    athena_workgroup = os.getenv("AWS_ATHENA_WORKGROUP", "primary").strip()

    raw_min_conf = os.getenv("AWS_REKOGNITION_MIN_CONFIDENCE", "50.0").strip()
    try:
        min_conf = float(raw_min_conf)
    except ValueError as exc:
        raise ValueError(
            f"AWS_REKOGNITION_MIN_CONFIDENCE must be a number (got '{raw_min_conf}')."
        ) from exc

    profile = os.getenv("AWS_PROFILE", "").strip() or None

    return AWSConfig(
        backend=backend,
        region=region,
        s3_bucket=s3_bucket,
        s3_uploads_prefix=s3_uploads_prefix,
        s3_results_prefix=s3_results_prefix,
        athena_results_prefix=athena_results_prefix,
        athena_output_location=athena_output_location,
        athena_database=athena_database,
        athena_table=athena_table,
        athena_workgroup=athena_workgroup,
        rekognition_min_confidence=min_conf,
        profile_name=profile,
    )


def with_backend_mode(config: AWSConfig, mode: str) -> AWSConfig:
    """Return a copy of AWSConfig with an explicit backend mode ('local' or 'aws')."""
    normalized = (mode or "local").strip().lower()
    if normalized not in VALID_BACKENDS:
        raise ValueError(
            f"Unsupported MODERATION_BACKEND '{mode}'. Expected 'local' or 'aws'."
        )
    return replace(config, backend=normalized)


def is_aws_configured(config: Optional[AWSConfig] = None) -> Tuple[bool, List[str]]:
    """Validate required AWS settings without making network calls."""
    cfg = config or load_aws_config()
    missing: List[str] = []

    if not cfg.region:
        missing.append("AWS_REGION")

    if not cfg.s3_bucket:
        missing.append("AWS_S3_BUCKET")

    if not cfg.athena_database:
        missing.append("AWS_ATHENA_DATABASE")

    if not cfg.athena_table:
        missing.append("AWS_ATHENA_TABLE")

    if not cfg.resolved_athena_output_location:
        missing.append("AWS_ATHENA_OUTPUT_LOCATION")

    return len(missing) == 0, missing


def create_boto3_session(config: Optional[AWSConfig] = None) -> "boto3.Session":
    """Create a Boto3 session using standard IAM role / env / AWS CLI credential chain."""
    import boto3

    cfg = config or load_aws_config()
    kwargs = {"region_name": cfg.region}
    if cfg.profile_name:
        kwargs["profile_name"] = cfg.profile_name
    return boto3.Session(**kwargs)
