from pathlib import Path
from typing import Any

from django.conf import settings

from apps.ai_pipeline.interfaces import BaseOCRAnalyzer, OCRResult


class RapidOCRAnalyzer(BaseOCRAnalyzer):
    """OCR analyzer backed by rapidocr-onnxruntime."""

    def __init__(self, min_confidence: float | None = None):
        self._engine: Any = None
        self.min_confidence = (
            min_confidence
            if min_confidence is not None
            else float(getattr(settings, "OCR_MIN_CONFIDENCE", 0.5))
        )

    def _get_engine(self):
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR(
                intra_op_num_threads=int(getattr(settings, "AI_CPU_THREADS", 2)),
                inter_op_num_threads=1,
                det_limit_side_len=int(getattr(settings, "OCR_DET_LIMIT_SIDE_LEN", 640)),
                det_limit_type="max",
                rec_batch_num=6,
            )
        return self._engine

    def extract_text(self, image_path: Path) -> OCRResult:
        engine = self._get_engine()
        # Images are already EXIF-oriented by pyvips, so skip the angle classifier
        result, _ = engine(str(image_path), use_det=True, use_cls=False, use_rec=True)
        if not result:
            return OCRResult(has_text=False, text="")

        lines: list[str] = []
        for item in result:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            text = str(item[1] or "").strip()
            try:
                score = float(item[2])
            except (TypeError, ValueError):
                score = 0.0
            if text and score >= self.min_confidence:
                lines.append(text)

        combined = "\n".join(lines).strip()
        return OCRResult(has_text=bool(combined), text=combined)
