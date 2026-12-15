from pathlib import Path
from typing import Any

import numpy as np
from django.conf import settings

from apps.ai_pipeline.interfaces import (
    BaseSemanticEmbedder,
    SemanticEmbeddingResult,
)


def _l2_normalize(vector: Any) -> list[float]:
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    return arr.tolist()


class FastEmbedCLIPAdapter(BaseSemanticEmbedder):
    """512-d CLIP image-text semantic embedder backed by fastembed ONNX models."""

    def __init__(
        self,
        vision_model: str | None = None,
        text_model: str | None = None,
    ):
        self._vision: Any = None
        self._text: Any = None
        self.vision_model = vision_model or getattr(
            settings, "CLIP_VISION_MODEL", "Qdrant/clip-ViT-B-32-vision"
        )
        self.text_model = text_model or getattr(
            settings, "CLIP_TEXT_MODEL", "Qdrant/clip-ViT-B-32-text"
        )
        self.cache_dir = str(
            getattr(settings, "FASTEMBED_CACHE_PATH", settings.STORAGE_ROOT / "models" / "fastembed")
        )

    def _get_vision(self):
        if self._vision is None:
            from fastembed import ImageEmbedding

            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
            self._vision = ImageEmbedding(
                model_name=self.vision_model,
                cache_dir=self.cache_dir,
            )
        return self._vision

    def _get_text(self):
        if self._text is None:
            from fastembed import TextEmbedding

            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
            self._text = TextEmbedding(
                model_name=self.text_model,
                cache_dir=self.cache_dir,
            )
        return self._text

    def embed_image(self, image_path: Path) -> SemanticEmbeddingResult:
        model = self._get_vision()
        embeddings = list(model.embed([str(image_path)]))
        if not embeddings:
            return SemanticEmbeddingResult(vector=[])
        return SemanticEmbeddingResult(vector=_l2_normalize(embeddings[0]))

    def embed_text(self, query: str) -> SemanticEmbeddingResult:
        cleaned = (query or "").strip()
        if not cleaned:
            return SemanticEmbeddingResult(vector=[])
        model = self._get_text()
        embeddings = list(model.embed([cleaned]))
        if not embeddings:
            return SemanticEmbeddingResult(vector=[])
        return SemanticEmbeddingResult(vector=_l2_normalize(embeddings[0]))
