from pathlib import Path
import threading
from typing import Any

from django.conf import settings
from PIL import Image, ImageOps

from apps.ai_pipeline.adapters.embedder_siglip2 import l2_normalize
from apps.ai_pipeline.interfaces import (
    BaseSemanticEmbedder,
    SemanticEmbeddingResult,
)


class FastEmbedCLIPAdapter(BaseSemanticEmbedder):
    """
    512-d CLIP image-text semantic embedder backed by fastembed ONNX models.
    Note: Photo.semantic_embedding is 768-d (SigLIP2); do not write 512-d vectors
    into a 768-d column without migrating the schema dimension first.
    """

    embedding_dim = 512
    DB_SEMANTIC_DIM = 768

    def __init__(
        self,
        vision_model: str | None = None,
        text_model: str | None = None,
    ):
        self._lock = threading.Lock()
        self._vision: Any = None
        self._text: Any = None
        self.vision_model = vision_model or getattr(
            settings, "CLIP_VISION_MODEL", "Qdrant/clip-ViT-B-32-vision"
        )
        self.text_model = text_model or getattr(
            settings, "CLIP_TEXT_MODEL", "Qdrant/clip-ViT-B-32-text"
        )
        self.cpu_threads = int(getattr(settings, "AI_CPU_THREADS", 2))
        self.cache_dir = str(
            getattr(settings, "FASTEMBED_CACHE_PATH", settings.STORAGE_ROOT / "models" / "fastembed")
        )

    def _validate_db_dim(self, vec: list[float]) -> list[float]:
        if vec and len(vec) != self.DB_SEMANTIC_DIM:
            raise ValueError(
                f"FastEmbedCLIPAdapter outputs {len(vec)}-d vectors, but PostgreSQL "
                f"semantic_embedding expects {self.DB_SEMANTIC_DIM}-d (SigLIP2)."
            )
        return vec

    def _get_vision(self):
        if self._vision is None:
            with self._lock:
                if self._vision is None:
                    from fastembed import ImageEmbedding

                    Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
                    self._vision = ImageEmbedding(
                        model_name=self.vision_model,
                        cache_dir=self.cache_dir,
                        threads=max(1, self.cpu_threads),
                    )
        return self._vision

    def _get_text(self):
        if self._text is None:
            with self._lock:
                if self._text is None:
                    from fastembed import TextEmbedding

                    Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
                    self._text = TextEmbedding(
                        model_name=self.text_model,
                        cache_dir=self.cache_dir,
                        threads=max(1, self.cpu_threads),
                    )
        return self._text

    def embed_image(self, image_path: Path) -> SemanticEmbeddingResult:
        model = self._get_vision()
        with Image.open(image_path) as img:
            oriented = ImageOps.exif_transpose(img).convert("RGB")
            embeddings = list(model.embed([oriented]))
        if not embeddings:
            return SemanticEmbeddingResult(vector=[])
        vec = l2_normalize(embeddings[0], expected_dim=self.embedding_dim)
        return SemanticEmbeddingResult(vector=self._validate_db_dim(vec))

    def embed_text(self, query: str) -> SemanticEmbeddingResult:
        cleaned = (query or "").strip()
        if not cleaned:
            return SemanticEmbeddingResult(vector=[])
        model = self._get_text()
        embeddings = list(model.embed([cleaned]))
        if not embeddings:
            return SemanticEmbeddingResult(vector=[])
        vec = l2_normalize(embeddings[0], expected_dim=self.embedding_dim)
        return SemanticEmbeddingResult(vector=self._validate_db_dim(vec))
