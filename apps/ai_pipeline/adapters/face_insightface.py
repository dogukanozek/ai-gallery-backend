from pathlib import Path
import threading
from typing import Any

import numpy as np
from django.conf import settings
from PIL import Image, ImageOps

from apps.ai_pipeline.adapters.embedder_siglip2 import l2_normalize
from apps.ai_pipeline.interfaces import BaseFaceAnalyzer, FaceDetectionResult


class InsightFaceAnalyzer(BaseFaceAnalyzer):
    """Face detection and 512-d ArcFace embedding analyzer backed by InsightFace."""

    def __init__(
        self,
        model_name: str | None = None,
        min_confidence: float | None = None,
    ):
        self._lock = threading.Lock()
        self._app: Any = None
        self.model_name = model_name or getattr(
            settings, "FACE_MODEL_NAME", "buffalo_l"
        )
        self.min_confidence = (
            min_confidence
            if min_confidence is not None
            else float(getattr(settings, "FACE_MIN_CONFIDENCE", 0.45))
        )
        self.det_size = int(getattr(settings, "FACE_DET_SIZE", 640))
        self.cpu_threads = int(getattr(settings, "AI_CPU_THREADS", 2))
        self.model_root = str(
            getattr(settings, "INSIGHTFACE_HOME", settings.STORAGE_ROOT / "models" / "insightface")
        )

    def _get_app(self):
        if self._app is None:
            with self._lock:
                if self._app is None:
                    import onnxruntime as ort
                    from insightface.app import FaceAnalysis

                    Path(self.model_root).mkdir(parents=True, exist_ok=True)
                    sess_opts = ort.SessionOptions()
                    sess_opts.intra_op_num_threads = min(2, max(1, self.cpu_threads))
                    sess_opts.inter_op_num_threads = 1
                    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    app = FaceAnalysis(
                        name=self.model_name,
                        root=self.model_root,
                        allowed_modules=["detection", "recognition"],
                        providers=["CPUExecutionProvider"],
                        sess_options=sess_opts,
                    )
                    app.prepare(ctx_id=-1, det_size=(self.det_size, self.det_size))
                    self._app = app
        return self._app

    def detect_and_embed(self, image_path: Path) -> list[FaceDetectionResult]:
        is_thumb = "thumbs_" in image_path.parts
        with Image.open(image_path) as img:
            oriented = (img if is_thumb else ImageOps.exif_transpose(img)).convert("RGB")
            bgr_array = np.ascontiguousarray(np.asarray(oriented)[:, :, ::-1])
            oriented.close()

        app = self._get_app()
        detected = app.get(bgr_array)

        results: list[FaceDetectionResult] = []
        for face in detected:
            score = float(getattr(face, "det_score", 0.0))
            if not np.isfinite(score) or score < self.min_confidence:
                continue

            bbox_raw = getattr(face, "bbox", None)
            embedding = getattr(face, "normed_embedding", None)
            if embedding is None:
                embedding = getattr(face, "embedding", None)
            if bbox_raw is None or embedding is None:
                continue

            normed = l2_normalize(embedding, expected_dim=512)
            if not normed:
                continue

            x1, y1, x2, y2 = [float(v) for v in bbox_raw[:4]]
            results.append(
                FaceDetectionResult(
                    bbox={"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    embedding=normed,
                    confidence=score,
                )
            )
        return results
