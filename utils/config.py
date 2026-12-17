"""Central configuration for the Local AI Image Moderation Application."""

from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Local directories (no cloud or AWS storage is used in this local application)
LOCAL_MODELS_DIR = BASE_DIR / "local_models"
TEST_DATA_DIR = BASE_DIR / "test_data"
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "moderation_history.db"

# Pretrained Hugging Face model settings
MODEL_ID = "Falconsai/nsfw_image_detection"
LOCAL_MODEL_DIR = LOCAL_MODELS_DIR / "Falconsai--nsfw_image_detection"
REQUIRED_MODEL_FILES = ("config.json", "preprocessor_config.json")
MODEL_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")

# Supported local image formats
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
SUPPORTED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}

# Guardrail for low-memory Windows laptops (in MB)
MIN_FREE_RAM_MB = 250
MIN_AVAILABLE_COMMIT_MB = 800

# Default moderation thresholds
DEFAULT_SAFE_THRESHOLD = 0.70
DEFAULT_FLAG_THRESHOLD = 0.60

# Model category metadata for beginner-friendly explanations
MODEL_LABELS = {
    "normal": "Normal / Safe visual content",
    "nsfw": "Explicit or NSFW (Not Safe For Work) content",
}

MODEL_LIMITATIONS_NOTE = (
    "Falconsai/nsfw_image_detection is a binary image classifier with only two "
    "categories (normal and nsfw). It does not detect violence, gore, weapons, "
    "hate symbols, drugs, or offensive text, and its confidence scores are "
    "probabilistic rather than guaranteed proof."
)
