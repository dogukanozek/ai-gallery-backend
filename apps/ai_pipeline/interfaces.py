from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class OCRResult:
    """Normalized output returned by any BaseOCRAnalyzer implementation."""

    has_text: bool
    text: str = ""


@dataclass(frozen=True)
class FaceDetectionResult:
    """Normalized output for a single detected face and its embedding vector."""

    bbox: dict[str, float]  # keys: x1, y1, x2, y2
    embedding: list[float]
    confidence: float


@dataclass(frozen=True)
class SemanticEmbeddingResult:
    """Normalized output for a photo or text query semantic embedding."""

    vector: list[float] = field(default_factory=list)


class BaseFaceAnalyzer(ABC):
    """Abstract interface for face detection and face embedding extraction."""

    @abstractmethod
    def detect_and_embed(self, image_path: Path) -> list[FaceDetectionResult]:
        """Detect faces in an image and return bounding boxes with embedding vectors."""
        raise NotImplementedError


class BaseOCRAnalyzer(ABC):
    """Abstract interface for detecting and extracting text from an image."""

    @abstractmethod
    def extract_text(self, image_path: Path) -> OCRResult:
        """Analyze an image and return whether text exists plus extracted content."""
        raise NotImplementedError


class BaseSemanticEmbedder(ABC):
    """Abstract interface for image-text multimodal semantic embeddings."""

    @abstractmethod
    def embed_image(self, image_path: Path) -> SemanticEmbeddingResult:
        """Compute a normalized vector embedding for an image."""
        raise NotImplementedError

    @abstractmethod
    def embed_text(self, query: str) -> SemanticEmbeddingResult:
        """Compute a normalized vector embedding for a natural-language search query."""
        raise NotImplementedError
