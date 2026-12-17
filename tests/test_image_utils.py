"""Tests for local image uploading, format validation, and RGB preprocessing."""

import io
from pathlib import Path

import pytest
from PIL import Image

from services.moderation_service import save_uploaded_test_image
from utils.exceptions import CorruptedImageError, UnsupportedImageFormatError
from utils.image_utils import get_image_metadata, load_and_validate_image


@pytest.mark.parametrize(
    "fixture_name",
    ["sample_png_bytes", "sample_jpeg_bytes", "sample_webp_bytes"],
)
def test_supported_image_formats_load_as_rgb(request, fixture_name: str) -> None:
    raw_bytes = request.getfixturevalue(fixture_name)
    img = load_and_validate_image(raw_bytes)
    assert isinstance(img, Image.Image)
    assert img.mode == "RGB"
    assert img.size == (256, 256)


def test_rgba_png_transparency_converts_cleanly_to_rgb(sample_rgba_png_bytes: bytes) -> None:
    img = load_and_validate_image(sample_rgba_png_bytes)
    meta = get_image_metadata(img)
    assert meta == {"width": 256, "height": 256, "mode": "RGB"}


def test_load_from_disk_path(sample_image_file: Path) -> None:
    img = load_and_validate_image(sample_image_file)
    assert img.mode == "RGB"
    assert img.size == (256, 256)


def test_rejects_unsupported_file_extension(tmp_path: Path) -> None:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("not an image")
    with pytest.raises(UnsupportedImageFormatError):
        load_and_validate_image(txt_file)


def test_rejects_unsupported_gif_bytes() -> None:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 20, 30)).save(buf, format="GIF")
    with pytest.raises(UnsupportedImageFormatError):
        load_and_validate_image(buf.getvalue())


def test_rejects_empty_and_corrupted_bytes(tmp_path: Path) -> None:
    with pytest.raises(CorruptedImageError):
        load_and_validate_image(b"")

    with pytest.raises(CorruptedImageError):
        load_and_validate_image(b"corrupted-not-an-image")

    missing = tmp_path / "does_not_exist.png"
    with pytest.raises(CorruptedImageError):
        load_and_validate_image(missing)


def test_save_uploaded_test_image_preserves_original(tmp_path: Path, sample_png_bytes: bytes) -> None:
    original_dir = tmp_path / "originals"
    test_data_dir = tmp_path / "test_data"
    original_dir.mkdir()
    original_file = original_dir / "my photo (1).png"
    original_file.write_bytes(sample_png_bytes)

    saved_copy = save_uploaded_test_image(
        raw_bytes=original_file.read_bytes(),
        original_filename=original_file.name,
        target_dir=test_data_dir,
    )

    assert saved_copy.is_file()
    assert saved_copy.parent == test_data_dir
    assert saved_copy.read_bytes() == sample_png_bytes
    assert original_file.is_file()
