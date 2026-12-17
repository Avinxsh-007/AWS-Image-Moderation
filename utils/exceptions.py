"""Custom exceptions for clear, beginner-friendly error handling."""


class ModerationAppError(Exception):
    """Base exception for the local image moderation application."""


class UnsupportedImageFormatError(ModerationAppError):
    """Raised when a file is not a supported JPG, JPEG, PNG, or WEBP image."""


class CorruptedImageError(ModerationAppError):
    """Raised when an image file is empty, unreadable, or corrupted."""


class ModelNotFoundError(ModerationAppError):
    """Raised when the local AI model files are missing."""


class ModelDownloadError(ModerationAppError):
    """Raised when downloading the pretrained model from Hugging Face fails."""


class InsufficientMemoryError(ModerationAppError):
    """Raised when available system RAM is too low to load or run the model."""


class ModelInferenceError(ModerationAppError):
    """Raised when local PyTorch/Transformers model inference fails."""
