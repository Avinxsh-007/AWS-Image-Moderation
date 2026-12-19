"""Local validation tests for undeployed AWS S3, IAM, and Athena templates."""

import json
import re
from pathlib import Path

import pytest

from utils.aws_config import AWSConfig, load_aws_config

AWS_DIR = Path(__file__).resolve().parent.parent / "aws"

JSON_TEMPLATES = [
    "s3_bucket_config.json",
    "iam_lambda_trust_policy.json",
    "iam_lambda_permissions_policy.json",
    "iam_streamlit_app_policy.json",
    "athena_workgroup_config.json",
    "lambda_s3_invoke_permission.json",
]


@pytest.mark.parametrize("filename", JSON_TEMPLATES)
def test_aws_json_templates_are_valid_and_free_of_secrets(filename: str) -> None:
    path = AWS_DIR / filename
    assert path.is_file(), f"Missing template: {path}"
    raw_text = path.read_text(encoding="utf-8")
    parsed = json.loads(raw_text)
    assert isinstance(parsed, dict)

    # Ensure no real AWS access keys or 12-digit account IDs are hardcoded
    assert not re.search(r"AKIA[0-9A-Z]{16}", raw_text)
    assert not re.search(r"arn:aws:[a-z0-9-]+:[a-z0-9-]*:\d{12}:", raw_text)


def test_s3_config_is_private_encrypted_and_non_recursive() -> None:
    cfg = json.loads((AWS_DIR / "s3_bucket_config.json").read_text(encoding="utf-8"))

    pab = cfg["PublicAccessBlockConfiguration"]
    assert pab["BlockPublicAcls"] is True
    assert pab["IgnorePublicAcls"] is True
    assert pab["BlockPublicPolicy"] is True
    assert pab["RestrictPublicBuckets"] is True

    sse = cfg["ServerSideEncryptionConfiguration"]["Rules"][0]["ApplyServerSideEncryptionByDefault"]
    assert sse["SSEAlgorithm"] == "AES256"

    # Event trigger must be scoped strictly to uploads/ to prevent recursive Lambda loops
    lambda_cfgs = cfg["NotificationConfiguration"]["LambdaFunctionConfigurations"]
    assert len(lambda_cfgs) == 1
    rules = lambda_cfgs[0]["Filter"]["Key"]["FilterRules"]
    assert {"Name": "prefix", "Value": "uploads/"} in rules


def test_iam_policies_follow_least_privilege() -> None:
    for policy_file in ("iam_lambda_permissions_policy.json", "iam_streamlit_app_policy.json"):
        policy = json.loads((AWS_DIR / policy_file).read_text(encoding="utf-8"))
        for stmt in policy["Statement"]:
            actions = stmt["Action"] if isinstance(stmt["Action"], list) else [stmt["Action"]]
            for action in actions:
                assert not action.endswith(":*"), f"Overbroad wildcard action '{action}' in {policy_file}"

    lambda_policy = json.loads(
        (AWS_DIR / "iam_lambda_permissions_policy.json").read_text(encoding="utf-8")
    )
    all_actions = [
        act
        for stmt in lambda_policy["Statement"]
        for act in (stmt["Action"] if isinstance(stmt["Action"], list) else [stmt["Action"]])
    ]
    assert "rekognition:DetectModerationLabels" in all_actions
    assert "s3:GetObject" in all_actions
    assert "s3:PutObject" in all_actions
    assert "s3:ListBucket" in all_actions

    # Lambda must read results/* (for head_object idempotency) and list only uploads/*/results/*
    results_stmt = [
        s for s in lambda_policy["Statement"]
        if s["Sid"] == "ReadAndWriteModerationJsonInResultsPrefixOnly"
    ][0]
    assert set(results_stmt["Action"]) == {"s3:GetObject", "s3:PutObject"}
    list_stmt = [
        s for s in lambda_policy["Statement"]
        if s["Sid"] == "ScopedListBucketForHeadObject404Handling"
    ][0]
    assert list_stmt["Condition"]["StringLike"]["s3:prefix"] == ["uploads/*", "results/*"]

    # Streamlit policy allows scoped s3:DeleteObject only on uploads/* and results/*
    st_policy = json.loads((AWS_DIR / "iam_streamlit_app_policy.json").read_text(encoding="utf-8"))
    del_stmt = [
        s for s in st_policy["Statement"]
        if s["Sid"] == "DeleteScopedTestModerationObjectsOnly"
    ][0]
    assert del_stmt["Action"] == ["s3:DeleteObject"]
    assert all(
        res.endswith("/uploads/*") or res.endswith("/results/*")
        for res in del_stmt["Resource"]
    )

    invoke_perm = json.loads((AWS_DIR / "lambda_s3_invoke_permission.json").read_text(encoding="utf-8"))
    assert invoke_perm["Principal"] == "s3.amazonaws.com"
    assert invoke_perm["Action"] == "lambda:InvokeFunction"


def test_athena_workgroup_and_sql_match_record_schema() -> None:
    wg = json.loads((AWS_DIR / "athena_workgroup_config.json").read_text(encoding="utf-8"))
    out_loc = wg["Configuration"]["ResultConfiguration"]["OutputLocation"]
    assert out_loc.startswith("s3://<YOUR_UNIQUE_S3_BUCKET>/")
    assert wg["Configuration"]["BytesScannedCutoffPerQuery"] > 0
    assert wg["Configuration"]["EngineVersion"]["SelectedEngineVersion"] == "Athena engine version 3"

    sql_text = (AWS_DIR / "athena_setup.sql").read_text(encoding="utf-8")
    assert "CREATE EXTERNAL TABLE" in sql_text
    assert "ALTER TABLE" in sql_text
    assert "ADD COLUMNS" in sql_text
    assert "JsonSerDe" in sql_text
    for col in (
        "filename",
        "s3_key",
        "predicted_label",
        "confidence",
        "all_scores",
        "rekognition_labels",
        "moderation_labels",
        "processing_mode",
        "decision",
        "processing_time_ms",
        "explanation",
        "limitations_note",
        "timestamp",
    ):
        assert col in sql_text


def test_athena_output_location_is_configurable(monkeypatch) -> None:
    monkeypatch.setenv("AWS_S3_BUCKET", "my-mod-bucket")
    monkeypatch.setenv("AWS_ATHENA_RESULTS_PREFIX", "custom-athena")
    monkeypatch.delenv("AWS_ATHENA_OUTPUT_LOCATION", raising=False)

    cfg = load_aws_config()
    assert cfg.resolved_athena_output_location == "s3://my-mod-bucket/custom-athena/"

    monkeypatch.setenv("AWS_ATHENA_OUTPUT_LOCATION", "s3://dedicated-athena-bucket/queries")
    cfg_override = load_aws_config()
    assert cfg_override.resolved_athena_output_location == "s3://dedicated-athena-bucket/queries/"

    with pytest.raises(ValueError):
        AWSConfig(athena_output_location="https://not-s3")
