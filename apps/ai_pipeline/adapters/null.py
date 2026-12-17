from pathlib import Path

from apps.ai_pipeline.interfaces import (
    BaseCaptionAnalyzer,
    BaseFaceAnalyzer,
    BaseOCRAnalyzer,
    BaseSemanticEmbedder,
    CaptionResult,
    FaceDetectionResult,
    OCRResult,
    SemanticEmbeddingResult,
)


class NullFaceAnalyzer(BaseFaceAnalyzer):
    """Default no-op face analyzer used before a concrete AI library is plugged in."""

    def detect_and_embed(self, image_path: Path) -> list[FaceDetectionResult]:
        return []


class NullOCRAnalyzer(BaseOCRAnalyzer):
    """Default no-op OCR analyzer used before a concrete OCR library is plugged in."""

    def extract_text(self, image_path: Path) -> OCRResult:
        return OCRResult(has_text=False, text="")


class NullSemanticEmbedder(BaseSemanticEmbedder):
    """Default no-op semantic embedder used before a concrete CLIP/SigLIP adapter is plugged in."""

    def embed_image(self, image_path: Path) -> SemanticEmbeddingResult:
        return SemanticEmbeddingResult(vector=[])

    def embed_text(self, query: str) -> SemanticEmbeddingResult:
        return SemanticEmbeddingResult(vector=[])


class NullCaptionAnalyzer(BaseCaptionAnalyzer):
    """Default no-op caption analyzer."""

    def describe(self, image_path: Path) -> CaptionResult:
        return CaptionResult(caption="")
