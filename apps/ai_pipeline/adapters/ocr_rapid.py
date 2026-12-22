import re
import threading
import unicodedata
from pathlib import Path
from typing import Any

from django.conf import settings
from PIL import Image, ImageOps

from apps.ai_pipeline.interfaces import BaseOCRAnalyzer, OCRResult

_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_HAS_ALNUM_RE = re.compile(r"\w", re.UNICODE)
_MIN_DOCUMENT_ALNUM_CHARS = 4


def _normalize_ocr_text(raw: Any) -> str:
    """Normalize fullwidth punctuation and collapse excess horizontal whitespace."""
    text = unicodedata.normalize("NFKC", str(raw or ""))
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def _is_noise_fragment(text: str, score: float, min_confidence: float) -> bool:
    """Filter empty tokens, pure punctuation symbols, and weak 1-char artifacts."""
    if not text or score < min_confidence:
        return True
    if not _HAS_ALNUM_RE.search(text):
        return True
    if len(text) == 1 and not text.isdigit() and score < max(min_confidence, 0.8):
        return True
    return False


def _is_meaningful_ocr_text(text: str) -> bool:
    """
    Reject OCR outputs that are only a single symbol or 2-3 stray characters
    so photos with tiny UI artifacts/logos aren't marked as has_text=True.
    """
    alnum_chars = [ch for ch in text if ch.isalnum()]
    if len(alnum_chars) < _MIN_DOCUMENT_ALNUM_CHARS:
        return False
    return any(sum(1 for ch in tok if ch.isalnum()) >= 2 for tok in text.split())


def _parse_bbox_metrics(bbox: Any) -> tuple[float, float, float] | None:
    """Return (x_min, y_center, height) from a 4-point OCR polygon, or None."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return None
    try:
        xs = [float(pt[0]) for pt in bbox]
        ys = [float(pt[1]) for pt in bbox]
    except (TypeError, ValueError, IndexError):
        return None
    x_min = min(xs)
    y_min = min(ys)
    y_max = max(ys)
    height = max(1.0, y_max - y_min)
    y_center = (y_min + y_max) / 2.0
    return (x_min, y_center, height)


def format_ocr_results(result: Any, min_confidence: float = 0.5) -> str:
    """
    Clean, filter, and spatially reconstruct readable lines from RapidOCR output.

    RapidOCR returns items shaped as [bbox, text, score]. Without grouping,
    multi-column text or split words end up as scattered single-word lines.
    """
    if not result:
        return ""

    with_bbox: list[tuple[float, float, float, str]] = []
    without_bbox: list[str] = []

    for item in result:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        text = _normalize_ocr_text(item[1])
        try:
            score = float(item[2])
        except (TypeError, ValueError):
            score = 0.0
        if _is_noise_fragment(text, score, min_confidence):
            continue

        metrics = _parse_bbox_metrics(item[0])
        if metrics is None:
            without_bbox.append(text)
        else:
            x_min, y_center, height = metrics
            with_bbox.append((x_min, y_center, height, text))

    # Sort top-to-bottom, then left-to-right before clustering into lines
    with_bbox.sort(key=lambda entry: (entry[1], entry[0]))

    line_clusters: list[dict[str, Any]] = []
    for x_min, y_center, height, text in with_bbox:
        placed = False
        if line_clusters:
            last = line_clusters[-1]
            tolerance = 0.55 * max(height, last["avg_height"])
            if abs(y_center - last["y_center"]) <= tolerance:
                count = len(last["items"])
                last["items"].append((x_min, text))
                last["y_center"] = (last["y_center"] * count + y_center) / (count + 1)
                last["avg_height"] = (last["avg_height"] * count + height) / (count + 1)
                placed = True
        if not placed:
            line_clusters.append(
                {
                    "y_center": y_center,
                    "avg_height": height,
                    "items": [(x_min, text)],
                }
            )

    lines: list[str] = []
    for cluster in line_clusters:
        cluster["items"].sort(key=lambda pair: pair[0])
        line = " ".join(text for _, text in cluster["items"]).strip()
        if line:
            lines.append(line)

    lines.extend(without_bbox)
    combined = "\n".join(lines).strip()
    if not _is_meaningful_ocr_text(combined):
        return ""
    return combined


class RapidOCRAnalyzer(BaseOCRAnalyzer):
    """OCR analyzer backed by rapidocr-onnxruntime."""

    def __init__(self, min_confidence: float | None = None):
        self._lock = threading.Lock()
        self._engine: Any = None
        self.min_confidence = (
            min_confidence
            if min_confidence is not None
            else float(getattr(settings, "OCR_MIN_CONFIDENCE", 0.5))
        )

    def _get_engine(self):
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    from rapidocr_onnxruntime import RapidOCR

                    self._engine = RapidOCR(
                        intra_op_num_threads=max(1, int(getattr(settings, "AI_CPU_THREADS", 2))),
                        inter_op_num_threads=1,
                        det_limit_side_len=int(getattr(settings, "OCR_DET_LIMIT_SIDE_LEN", 640)),
                        det_limit_type="max",
                        rec_batch_num=max(1, int(getattr(settings, "OCR_REC_BATCH_NUM", 1))),
                    )
        return self._engine

    def extract_text(self, image_path: Path) -> OCRResult:
        engine = self._get_engine()
        # Thumbnails under thumbs_* are already EXIF-oriented by pyvips.
        # For raw originals fallback, apply EXIF orientation explicitly.
        is_thumb = "thumbs_" in image_path.parts
        if is_thumb:
            result, _ = engine(str(image_path), use_det=True, use_cls=False, use_rec=True)
        else:
            import numpy as np

            with Image.open(image_path) as img:
                oriented = ImageOps.exif_transpose(img).convert("RGB")
                arr = np.asarray(oriented)
            result, _ = engine(arr, use_det=True, use_cls=False, use_rec=True)
        combined = format_ocr_results(result, min_confidence=self.min_confidence)
        return OCRResult(has_text=bool(combined), text=combined)
