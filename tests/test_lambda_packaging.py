"""Tests for offline AWS Lambda zip packaging layout."""

import importlib.util
from pathlib import Path
import sys
import zipfile

from scripts.package_lambda import package_lambda


def test_package_lambda_creates_importable_zip_archive(tmp_path: Path) -> None:
    out_zip = tmp_path / "lambda_moderation.zip"
    built_path = package_lambda(output_zip=out_zip)
    assert built_path.is_file()

    with zipfile.ZipFile(built_path, "r") as zf:
        names = set(zf.namelist())
        assert "aws_lambda/__init__.py" in names
        assert "aws_lambda/handler.py" in names
        assert "aws_lambda/rekognition_policy.py" in names
        assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)

    # Verify aws_lambda.handler.lambda_handler is importable directly from the zip root
    sys.path.insert(0, str(built_path))
    try:
        spec = importlib.util.find_spec("aws_lambda.handler")
        assert spec is not None
    finally:
        sys.path.remove(str(built_path))
