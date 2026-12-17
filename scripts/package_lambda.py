"""Offline packager that builds dist/lambda_moderation.zip for AWS Lambda.

Packages the aws_lambda/ directory at the archive root so the AWS Lambda runtime
can import `aws_lambda.handler.lambda_handler` cleanly without missing-module errors.
"""

import argparse
from pathlib import Path
import zipfile

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE_DIR = BASE_DIR / "aws_lambda"
DEFAULT_OUTPUT_ZIP = BASE_DIR / "dist" / "lambda_moderation.zip"


def package_lambda(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    output_zip: Path = DEFAULT_OUTPUT_ZIP,
) -> Path:
    """Create a reproducible zip archive containing aws_lambda/*.py."""
    src = Path(source_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Lambda source directory not found: {src}")

    py_files = sorted(
        p for p in src.rglob("*.py")
        if "__pycache__" not in p.parts
    )
    if not py_files:
        raise ValueError(f"No Python files found inside {src}")

    out = Path(output_zip).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in py_files:
            arcname = (Path(src.name) / file_path.relative_to(src)).as_posix()
            zf.write(file_path, arcname=arcname)

    return out


def _cli_main() -> int:
    parser = argparse.ArgumentParser(
        description="Build offline AWS Lambda deployment zip (aws_lambda.handler.lambda_handler)."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_ZIP)
    args = parser.parse_args()
    zip_path = package_lambda(output_zip=args.output)
    print(f"Created Lambda package: {zip_path}")
    print("Configured AWS Lambda Handler: aws_lambda.handler.lambda_handler")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
