"""Shared pytest fixtures using harmless synthetic images and local offline model."""

import io
import os
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

# Ensure tests run 100% offline with zero Hugging Face Hub network calls
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from models.classifier import LocalImageModeratorModel


def make_harmless_image_bytes(fmt: str = "PNG", mode: str = "RGB") -> bytes:
    """Create a harmless synthetic landscape image in memory for testing."""
    if mode == "RGBA":
        img = Image.new("RGBA", (256, 256), (135, 206, 235, 180))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 170, 256, 256], fill=(60, 179, 113, 255))
    else:
        img = Image.new("RGB", (256, 256), (135, 206, 235))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 170, 256, 256], fill=(60, 179, 113))
        draw.ellipse([180, 25, 230, 75], fill=(255, 223, 0))

    buffer = io.BytesIO()
    img.save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture(scope="session")
def sample_png_bytes() -> bytes:
    return make_harmless_image_bytes("PNG", "RGB")


@pytest.fixture(scope="session")
def sample_rgba_png_bytes() -> bytes:
    return make_harmless_image_bytes("PNG", "RGBA")


@pytest.fixture(scope="session")
def sample_jpeg_bytes() -> bytes:
    return make_harmless_image_bytes("JPEG", "RGB")


@pytest.fixture(scope="session")
def sample_webp_bytes() -> bytes:
    return make_harmless_image_bytes("WEBP", "RGB")


@pytest.fixture(scope="session")
def local_moderator_model() -> LocalImageModeratorModel:
    """Load the local Falconsai/nsfw_image_detection model once for the test session."""
    model = LocalImageModeratorModel(allow_download=False)
    model.load()
    return model


@pytest.fixture()
def sample_image_file(tmp_path: Path, sample_png_bytes: bytes) -> Path:
    """Write a harmless PNG file to a temporary directory."""
    path = tmp_path / "harmless_landscape.png"
    path.write_bytes(sample_png_bytes)
    return path
