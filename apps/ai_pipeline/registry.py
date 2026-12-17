from functools import lru_cache

from django.conf import settings
from django.utils.module_loading import import_string

from apps.ai_pipeline.interfaces import (
    BaseCaptionAnalyzer,
    BaseFaceAnalyzer,
    BaseOCRAnalyzer,
    BaseSemanticEmbedder,
)


def _load_adapter(dotted_path: str, expected_base: type):
    cls = import_string(dotted_path)
    instance = cls()
    if not isinstance(instance, expected_base):
        raise TypeError(
            f"Adapter '{dotted_path}' must implement {expected_base.__name__}."
        )
    return instance


@lru_cache(maxsize=4)
def get_face_analyzer(dotted_path: str | None = None) -> BaseFaceAnalyzer:
    path = dotted_path or settings.AI_FACE_ADAPTER
    return _load_adapter(path, BaseFaceAnalyzer)


@lru_cache(maxsize=4)
def get_ocr_analyzer(dotted_path: str | None = None) -> BaseOCRAnalyzer:
    path = dotted_path or settings.AI_OCR_ADAPTER
    return _load_adapter(path, BaseOCRAnalyzer)


@lru_cache(maxsize=4)
def get_semantic_embedder(dotted_path: str | None = None) -> BaseSemanticEmbedder:
    path = dotted_path or settings.AI_EMBEDDER_ADAPTER
    return _load_adapter(path, BaseSemanticEmbedder)


@lru_cache(maxsize=4)
def get_caption_analyzer(dotted_path: str | None = None) -> BaseCaptionAnalyzer:
    path = dotted_path or settings.AI_CAPTION_ADAPTER
    return _load_adapter(path, BaseCaptionAnalyzer)
