"""Local image classification inference using Falconsai/nsfw_image_detection."""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Union

import torch
import torch.nn.functional as F
from PIL import Image

from models.model_loader import load_local_model, resolve_device
from utils.config import LOCAL_MODEL_DIR, MODEL_ID
from utils.exceptions import InsufficientMemoryError, ModelInferenceError
from utils.image_utils import load_and_validate_image


@dataclass
class InferenceResult:
    """Structured output returned by local AI model inference."""

    predicted_label: str
    confidence: float
    all_scores: Dict[str, float]
    processing_time_ms: float
    model_id: str
    device: str


class LocalImageModeratorModel:
    """Runs local ViT image classification on validated RGB images (CPU or optional GPU)."""

    def __init__(
        self,
        model_dir: Path = LOCAL_MODEL_DIR,
        allow_download: bool = True,
        device: Optional[str] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.allow_download = allow_download
        self.device = resolve_device(device)
        self.processor = None
        self.model = None

    def load(self) -> None:
        """Load the processor and PyTorch ViT model into memory if not already loaded."""
        if self.processor is None or self.model is None:
            self.processor, self.model = load_local_model(
                model_dir=self.model_dir,
                allow_download=self.allow_download,
                device=self.device,
            )
            # Align device attribute in case GPU fell back to CPU
            self.device = str(next(self.model.parameters()).device.type)

    def preprocess(self, image: Image.Image) -> Dict[str, torch.Tensor]:
        """Resize (224x224) and normalize an RGB Pillow image into PyTorch tensors."""
        self.load()
        if image.mode != "RGB":
            image = image.convert("RGB")
        return self.processor(images=image, return_tensors="pt")

    def predict_image(
        self,
        source: Union[str, Path, bytes, Image.Image],
    ) -> InferenceResult:
        """Run local preprocessing and model inference on a single image."""
        if isinstance(source, Image.Image):
            rgb_image = source.convert("RGB") if source.mode != "RGB" else source
        else:
            rgb_image = load_and_validate_image(source)

        # Ensure the local model is loaded before timing image inference
        self.load()
        start_time = time.perf_counter()

        try:
            inputs = self.preprocess(rgb_image)
            inputs = {key: tensor.to(self.device) for key, tensor in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probabilities = F.softmax(logits, dim=-1)[0]

            id2label = self.model.config.id2label
            all_scores: Dict[str, float] = {}
            for idx, score in enumerate(probabilities.tolist()):
                label = id2label.get(idx, id2label.get(str(idx), f"class_{idx}"))
                all_scores[label] = float(score)

            predicted_idx = int(torch.argmax(probabilities).item())
            predicted_label = id2label.get(
                predicted_idx,
                id2label.get(str(predicted_idx), f"class_{predicted_idx}"),
            )
            confidence = float(probabilities[predicted_idx].item())
        except InsufficientMemoryError:
            raise
        except MemoryError as exc:
            raise InsufficientMemoryError(
                "Ran out of memory during local model inference."
            ) from exc
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise InsufficientMemoryError(
                    "PyTorch ran out of memory during inference."
                ) from exc
            raise ModelInferenceError(f"Model inference failed: {exc}") from exc
        except Exception as exc:
            raise ModelInferenceError(f"Unexpected inference error: {exc}") from exc

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return InferenceResult(
            predicted_label=predicted_label,
            confidence=confidence,
            all_scores=all_scores,
            processing_time_ms=elapsed_ms,
            model_id=MODEL_ID,
            device=self.device,
        )


def _cli_main(argv: Optional[list[str]] = None) -> int:
    """Run a quick command-line inference test on one local image."""
    parser = argparse.ArgumentParser(
        description="Test local Falconsai/nsfw_image_detection inference on one image."
    )
    parser.add_argument("image_path", type=Path, help="Path to a local image file.")
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="Fail instead of downloading if local_models/ is not populated yet.",
    )
    args = parser.parse_args(argv)

    moderator_model = LocalImageModeratorModel(allow_download=not args.offline_only)
    result = moderator_model.predict_image(args.image_path)

    print(f"Model:           {result.model_id} ({result.device})")
    print(f"Predicted Label: {result.predicted_label}")
    print(f"Confidence:      {result.confidence:.4f} ({result.confidence * 100:.2f}%)")
    print(f"Processing Time: {result.processing_time_ms:.1f} ms")
    print("All Category Probabilities:")
    for label, score in sorted(result.all_scores.items(), key=lambda x: x[1], reverse=True):
        print(f"  - {label}: {score:.4f} ({score * 100:.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
