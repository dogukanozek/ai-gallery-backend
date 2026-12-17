from pathlib import Path
from typing import Any

import numpy as np
from django.conf import settings
from PIL import Image, ImageOps

from apps.ai_pipeline.interfaces import BaseFaceAnalyzer, FaceDetectionResult


class InsightFaceAnalyzer(BaseFaceAnalyzer):
    """Face detection and 512-d ArcFace embedding analyzer backed by InsightFace."""

    def __init__(
        self,
        model_name: str | None = None,
        min_confidence: float | None = None,
    ):
        self._app: Any = None
        self.model_name = model_name or getattr(
            settings, "FACE_MODEL_NAME", "buffalo_sc"
        )
        self.min_confidence = (
            min_confidence
            if min_confidence is not None
            else float(getattr(settings, "FACE_MIN_CONFIDENCE", 0.5))
        )
        self.det_size = int(getattr(settings, "FACE_DET_SIZE", 480))
        self.model_root = str(
            getattr(settings, "INSIGHTFACE_HOME", settings.STORAGE_ROOT / "models" / "insightface")
        )

    def _get_app(self):
        if self._app is None:
            from insightface.app import FaceAnalysis

            Path(self.model_root).mkdir(parents=True, exist_ok=True)
            app = FaceAnalysis(
                name=self.model_name,
                root=self.model_root,
                allowed_modules=["detection", "recognition"],
                providers=["CPUExecutionProvider"],
            )
            app.prepare(ctx_id=-1, det_size=(self.det_size, self.det_size))
            self._app = app
        return self._app

    def detect_and_embed(self, image_path: Path) -> list[FaceDetectionResult]:
        with Image.open(image_path) as img:
            oriented = ImageOps.exif_transpose(img).convert("RGB")
            rgb_array = np.asarray(oriented)

        # InsightFace expects BGR uint8 numpy array
        bgr_array = rgb_array[:, :, ::-1].copy()
        app = self._get_app()
        detected = app.get(bgr_array)

        results: list[FaceDetectionResult] = []
        for face in detected:
            score = float(getattr(face, "det_score", 0.0))
            if score < self.min_confidence:
                continue

            bbox_raw = getattr(face, "bbox", None)
            embedding = getattr(face, "normed_embedding", None)
            if embedding is None:
                embedding = getattr(face, "embedding", None)
            if bbox_raw is None or embedding is None:
                continue

            vec = np.asarray(embedding, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm

            x1, y1, x2, y2 = [float(v) for v in bbox_raw[:4]]
            results.append(
                FaceDetectionResult(
                    bbox={"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    embedding=vec.tolist(),
                    confidence=score,
                )
            )
        return results
