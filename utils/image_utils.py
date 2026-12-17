"""Local image loading, validation, and RGB preprocessing helpers."""

import io
from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from utils.config import SUPPORTED_EXTENSIONS, SUPPORTED_PIL_FORMATS
from utils.exceptions import (
    CorruptedImageError,
    InsufficientMemoryError,
    UnsupportedImageFormatError,
)


def validate_image_extension(file_path: Path) -> None:
    """Ensure the file extension is one of JPG, JPEG, PNG, or WEBP."""
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(SUPPORTED_EXTENSIONS)
        raise UnsupportedImageFormatError(
            f"Unsupported file extension '{ext or '(none)'}'. Supported formats: {allowed}."
        )


def _convert_to_rgb(image: Image.Image) -> Image.Image:
    """Convert any Pillow image mode (e.g., RGBA, P, L) cleanly into 3-channel RGB."""
    # Fix orientation using EXIF tags if present (common on phone photos)
    image = ImageOps.exif_transpose(image)

    if image.mode == "RGB":
        return image

    # Composite transparent images (PNG/WEBP with alpha) onto a white background
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background

    return image.convert("RGB")


def load_and_validate_image(source: Union[str, Path, bytes]) -> Image.Image:
    """Load a local image file or raw bytes, validate integrity, and return RGB Pillow Image."""
    raw_bytes: bytes

    if isinstance(source, (str, Path)):
        file_path = Path(source)
        if not file_path.exists() or not file_path.is_file():
            raise CorruptedImageError(f"Image file not found: {file_path}")
        validate_image_extension(file_path)
        try:
            raw_bytes = file_path.read_bytes()
        except OSError as exc:
            raise CorruptedImageError(f"Unable to read image file '{file_path}': {exc}") from exc
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    else:
        raise TypeError("source must be a file path (str/Path) or bytes.")

    if not raw_bytes:
        raise CorruptedImageError("The uploaded or selected image file is empty (0 bytes).")

    # Step 1: Verify image headers and format using Pillow
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_check:
            img_format = (img_check.format or "").upper()
            if img_format not in SUPPORTED_PIL_FORMATS:
                allowed = ", ".join(sorted(SUPPORTED_PIL_FORMATS))
                raise UnsupportedImageFormatError(
                    f"Unsupported image format '{img_format or 'UNKNOWN'}'. "
                    f"Supported formats: {allowed}."
                )
            img_check.verify()
    except UnsupportedImageFormatError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise CorruptedImageError(f"Image appears corrupted or unreadable: {exc}") from exc
    except MemoryError as exc:
        raise InsufficientMemoryError("Not enough memory to verify the image.") from exc

    # Step 2: Confirm OpenCV can also decode valid pixel dimensions
    try:
        np_buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
        cv_img = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
        if cv_img is None or cv_img.size == 0 or cv_img.shape[0] <= 0 or cv_img.shape[1] <= 0:
            raise CorruptedImageError("OpenCV could not decode valid pixels from this image.")
    except CorruptedImageError:
        raise
    except MemoryError as exc:
        raise InsufficientMemoryError("Not enough memory to decode image pixels.") from exc
    except Exception as exc:
        raise CorruptedImageError(f"OpenCV image validation failed: {exc}") from exc

    # Step 3: Re-open with Pillow after verify() and convert to clean RGB
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            rgb_image = _convert_to_rgb(img)
            return rgb_image
    except MemoryError as exc:
        raise InsufficientMemoryError("Not enough memory to convert image to RGB.") from exc
    except Exception as exc:
        raise CorruptedImageError(f"Failed to decode RGB image data: {exc}") from exc


def get_image_metadata(image: Image.Image) -> dict:
    """Return basic dimensions and color mode for display in UI or logs."""
    width, height = image.size
    return {
        "width": width,
        "height": height,
        "mode": image.mode,
    }
