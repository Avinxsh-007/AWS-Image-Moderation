"""Tests for local Falconsai/nsfw_image_detection loading, preprocessing, and inference."""

from pathlib import Path

import pytest
import torch

from models.classifier import InferenceResult, LocalImageModeratorModel
from models.model_loader import is_model_downloaded
from utils.config import LOCAL_MODEL_DIR, MODEL_ID
from utils.exceptions import InsufficientMemoryError, ModelNotFoundError
from utils.image_utils import load_and_validate_image
from utils.memory_utils import ensure_sufficient_memory


def test_local_model_files_present() -> None:
    assert is_model_downloaded(LOCAL_MODEL_DIR) is True


def test_preprocessing_produces_expected_tensor_shape(
    local_moderator_model: LocalImageModeratorModel,
    sample_png_bytes: bytes,
) -> None:
    rgb_image = load_and_validate_image(sample_png_bytes)
    inputs = local_moderator_model.preprocess(rgb_image)
    assert "pixel_values" in inputs
    assert isinstance(inputs["pixel_values"], torch.Tensor)
    assert tuple(inputs["pixel_values"].shape) == (1, 3, 224, 224)


def test_real_local_inference_and_confidence_scores(
    local_moderator_model: LocalImageModeratorModel,
    sample_png_bytes: bytes,
    sample_jpeg_bytes: bytes,
) -> None:
    for raw_bytes in (sample_png_bytes, sample_jpeg_bytes):
        result = local_moderator_model.predict_image(raw_bytes)
        assert isinstance(result, InferenceResult)
        assert result.model_id == MODEL_ID
        assert result.device in ("cpu", "cuda")
        assert result.processing_time_ms > 0.0

        expected_labels = {"normal", "nsfw"}
        assert set(result.all_scores.keys()) == expected_labels
        assert result.predicted_label in expected_labels
        assert 0.0 <= result.confidence <= 1.0
        assert sum(result.all_scores.values()) == pytest.approx(1.0, abs=1e-4)
        assert result.predicted_label == "normal"


def test_missing_local_model_raises_error(tmp_path: Path) -> None:
    missing_dir = tmp_path / "nonexistent_model"
    model = LocalImageModeratorModel(model_dir=missing_dir, allow_download=False)
    with pytest.raises(ModelNotFoundError):
        model.load()


def test_insufficient_memory_raises_error() -> None:
    with pytest.raises(InsufficientMemoryError):
        ensure_sufficient_memory(min_required_mb=10_000_000, min_commit_mb=10_000_000)
