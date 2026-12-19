"""Local model download and offline loading for Falconsai/nsfw_image_detection."""

from pathlib import Path
from typing import Optional, Tuple

import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

from utils.config import (
    LOCAL_MODEL_DIR,
    MODEL_ID,
    MODEL_WEIGHT_FILES,
    REQUIRED_MODEL_FILES,
)
from utils.exceptions import (
    InsufficientMemoryError,
    ModelDownloadError,
    ModelNotFoundError,
)
from utils.memory_utils import ensure_sufficient_memory


def resolve_device(preferred_device: Optional[str] = None) -> str:
    """Use optional CUDA GPU when explicitly available, otherwise fall back to CPU."""
    if preferred_device:
        if preferred_device == "cuda" and torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def is_model_downloaded(model_dir: Path = LOCAL_MODEL_DIR) -> bool:
    """Return True if all required config and weight files exist locally."""
    if not model_dir.exists() or not model_dir.is_dir():
        return False

    has_required_configs = all((model_dir / fname).is_file() for fname in REQUIRED_MODEL_FILES)
    has_weights = any((model_dir / wname).is_file() for wname in MODEL_WEIGHT_FILES)
    return has_required_configs and has_weights


def download_model_locally(
    model_id: str = MODEL_ID,
    target_dir: Path = LOCAL_MODEL_DIR,
) -> Path:
    """Download the pretrained model once from Hugging Face and save it locally."""
    ensure_sufficient_memory()
    target_dir.mkdir(parents=True, exist_ok=True)

    try:
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForImageClassification.from_pretrained(model_id)

        processor.save_pretrained(target_dir)
        model.save_pretrained(target_dir)
    except MemoryError as exc:
        raise InsufficientMemoryError(
            "Ran out of system memory while downloading/loading the AI model."
        ) from exc
    except Exception as exc:
        raise ModelDownloadError(
            f"Failed to download model '{model_id}' from Hugging Face. "
            f"Check your internet connection for the one-time setup. Details: {exc}"
        ) from exc

    return target_dir



def load_local_model(
    model_dir: Path = LOCAL_MODEL_DIR,
    allow_download: bool = True,
    device: Optional[str] = None,
) -> Tuple[AutoImageProcessor, AutoModelForImageClassification]:
    """Load processor and ViT model from local disk (downloading once if needed)."""

    # 1. Check model availability before checking system memory.
    if not is_model_downloaded(model_dir):
        if not allow_download:
            raise ModelNotFoundError(
                f"Local model files were not found in '{model_dir}'. "
                "Allow automatic download on first run while connected to the "
                "internet to download Falconsai/nsfw_image_detection locally."
            )

        # Download function performs its own memory check.
        download_model_locally(model_id=MODEL_ID, target_dir=model_dir)

    # 2. Check memory only after confirming model availability.
    ensure_sufficient_memory()

    target_device = resolve_device(device)

    try:
        # Local-only loading prevents external network calls.
        processor = AutoImageProcessor.from_pretrained(
            str(model_dir),
            local_files_only=True,
        )
        model = AutoModelForImageClassification.from_pretrained(
            str(model_dir),
            local_files_only=True,
        )
        model.to(torch.device(target_device))
        model.eval()

        return processor, model

    except FileNotFoundError as exc:
        raise ModelNotFoundError(
            f"Missing model file in '{model_dir}': {exc}"
        ) from exc

    except MemoryError as exc:
        raise InsufficientMemoryError(
            "Insufficient RAM to load the local AI model into memory."
        ) from exc

    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            if target_device == "cuda":
                return load_local_model(
                    model_dir=model_dir,
                    allow_download=False,
                    device="cpu",
                )

            raise InsufficientMemoryError(
                "PyTorch ran out of memory while loading the model."
            ) from exc

        raise ModelNotFoundError(
            f"Failed to load local model from '{model_dir}': {exc}"
        ) from exc
