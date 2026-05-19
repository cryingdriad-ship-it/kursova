from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import torch
from PIL import Image


DEFAULT_MODEL_ID = "mattmdjaga/segformer_b2_clothes"


def load_image_processor(model_id: str) -> Any:
    """
    Create an image processor without hard requiring torchvision.

    Some environments (notably Python 3.13) may not have a prebuilt torchvision
    wheel, and `AutoImageProcessor` can fail during backend checks.
    """
    try:
        from transformers import AutoImageProcessor

        return AutoImageProcessor.from_pretrained(model_id, use_fast=False)
    except Exception:
        try:
            from transformers import SegformerImageProcessor

            return SegformerImageProcessor.from_pretrained(model_id)
        except Exception as segformer_error:
            raise ImportError(
                "Не вдалося ініціалізувати image processor для моделі. "
                "Спробуйте встановити torchvision (`pip install torchvision`) "
                "або використати версію Python, для якої доступні колеса torchvision."
            ) from segformer_error


def normalize_id2label(id2label: Mapping[object, object]) -> Dict[int, str]:
    """Convert model id2label mapping into a normalized int->str dictionary."""
    normalized: Dict[int, str] = {}
    for raw_key, raw_value in id2label.items():
        try:
            key = int(raw_key)
        except (TypeError, ValueError):
            continue
        value = str(raw_value).strip()
        if value:
            normalized[key] = value
    return dict(sorted(normalized.items(), key=lambda item: item[0]))


def auto_pick_clothing_labels(id2label: Mapping[int, str]) -> List[int]:
    """Pick clothing-like classes from id2label, excluding common background labels."""
    if not id2label:
        return []

    include_keywords = (
        "cloth",
        "clothes",
        "shirt",
        "t-shirt",
        "tee",
        "top",
        "blouse",
        "jacket",
        "coat",
        "sweater",
        "hoodie",
        "dress",
        "skirt",
        "pants",
        "trousers",
        "jeans",
        "shorts",
        "shoe",
        "sneaker",
        "boot",
        "sock",
        "hat",
        "cap",
        "scarf",
        "glove",
        "belt",
    )
    exclude_keywords = (
        "background",
        "bg",
        "null",
        "none",
        "unlabel",
        "skin",
        "face",
        "hair",
        "person",
        "human",
        "body",
        "arm",
        "leg",
    )

    selected: List[int] = []
    for class_id, raw_name in sorted(id2label.items(), key=lambda item: item[0]):
        name = raw_name.lower()
        if any(ex in name for ex in exclude_keywords):
            continue
        if any(inc in name for inc in include_keywords):
            selected.append(class_id)

    if selected:
        return selected

    # Fallback if labels are generic and keywords are not helpful.
    return [class_id for class_id in sorted(id2label.keys()) if class_id != 0]


def build_binary_mask(segmentation: np.ndarray, selected_class_ids: Iterable[int]) -> np.ndarray:
    """Build binary uint8 mask (0 or 255) for selected classes."""
    selected: Set[int] = {int(class_id) for class_id in selected_class_ids}
    if segmentation.ndim != 2:
        raise ValueError("Segmentation map must be a 2D array.")
    if not selected:
        return np.zeros_like(segmentation, dtype=np.uint8)
    mask = np.isin(segmentation, list(selected))
    return mask.astype(np.uint8) * 255


def overlay_mask(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0),
    alpha: float = 0.45,
) -> np.ndarray:
    """Overlay a binary mask on top of an RGB image."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Input image must be an RGB image with shape (H, W, 3).")
    if binary_mask.shape != image_rgb.shape[:2]:
        raise ValueError("Mask size must match input image size.")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("Alpha must be in range [0, 1].")

    overlay = image_rgb.copy()
    mask = binary_mask > 0
    if np.any(mask):
        color_arr = np.array(color, dtype=np.float32)
        blended = (1.0 - alpha) * overlay[mask].astype(np.float32) + alpha * color_arr
        overlay[mask] = blended.clip(0, 255).astype(np.uint8)
    return overlay


def build_class_presence(segmentation: np.ndarray, id2label: Mapping[int, str]) -> Dict[int, Dict[str, object]]:
    """Build class presence summary with pixel counts per class."""
    if segmentation.ndim != 2:
        raise ValueError("Segmentation map must be a 2D array.")

    unique_ids, counts = np.unique(segmentation, return_counts=True)
    presence: Dict[int, Dict[str, object]] = {}
    for class_id, pixel_count in zip(unique_ids.tolist(), counts.tolist()):
        class_id_int = int(class_id)
        presence[class_id_int] = {
            "label": id2label.get(class_id_int, f"class_{class_id_int}"),
            "pixels": int(pixel_count),
        }
    return presence


@dataclass
class SegmentationOutput:
    id2label: Dict[int, str]
    segmentation_map: np.ndarray
    selected_class_ids: List[int]
    binary_mask: np.ndarray
    overlay_image: np.ndarray
    class_presence: Dict[int, Dict[str, object]]


class ClothingSegmenter:
    """Run semantic segmentation for clothing and post-process outputs."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID):
        from transformers import AutoModelForSemanticSegmentation

        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = load_image_processor(model_id)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.id2label = normalize_id2label(getattr(self.model.config, "id2label", {}))

    def _predict_segmentation_map(self, image: Image.Image) -> np.ndarray:
        """Predict segmentation map for a PIL image and resize to original size."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        original_size = image.size  # (W, H)
        with torch.no_grad():
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            logits = outputs.logits
            upsampled_logits = torch.nn.functional.interpolate(
                logits,
                size=(original_size[1], original_size[0]),
                mode="bilinear",
                align_corners=False,
            )
            predicted = upsampled_logits.argmax(dim=1)[0]
        return predicted.detach().cpu().numpy().astype(np.int32)

    def segment(
        self,
        image: Image.Image,
        selected_class_ids: Optional[Sequence[int]] = None,
        overlay_color: Tuple[int, int, int] = (0, 255, 0),
        overlay_alpha: float = 0.45,
    ) -> SegmentationOutput:
        """Run model inference and construct output artifacts."""
        segmentation_map = self._predict_segmentation_map(image)
        rgb_image = np.array(image.convert("RGB"))
        class_presence = build_class_presence(segmentation_map, self.id2label)

        if selected_class_ids is None:
            selected = auto_pick_clothing_labels(self.id2label)
        else:
            selected = [int(class_id) for class_id in selected_class_ids]

        binary_mask = build_binary_mask(segmentation_map, selected)

        # Add contours to make segmentation borders easier to see.
        edges = cv2.Canny(binary_mask, 100, 200)
        overlay = overlay_mask(rgb_image, binary_mask, color=overlay_color, alpha=overlay_alpha)
        overlay[edges > 0] = np.array([255, 255, 255], dtype=np.uint8)

        return SegmentationOutput(
            id2label=self.id2label,
            segmentation_map=segmentation_map,
            selected_class_ids=selected,
            binary_mask=binary_mask,
            overlay_image=overlay,
            class_presence=class_presence,
        )
