from functools import lru_cache
import threading

from django.conf import settings
from django.core.signals import setting_changed
from django.utils.module_loading import import_string

from apps.ai_pipeline.interfaces import (
    BaseCaptionAnalyzer,
    BaseFaceAnalyzer,
    BaseOCRAnalyzer,
    BaseSemanticEmbedder,
)

_registry_lock = threading.Lock()


@lru_cache(maxsize=16)
def _get_cached_adapter(dotted_path: str, expected_base: type):
    cls = import_string(dotted_path)
    instance = cls()
    if not isinstance(instance, expected_base):
        raise TypeError(
            f"Adapter '{dotted_path}' must implement {expected_base.__name__}."
        )
    return instance


def _resolve_adapter(dotted_path: str, expected_base: type):
    with _registry_lock:
        return _get_cached_adapter(dotted_path, expected_base)


def clear_adapter_cache(**kwargs) -> None:
    with _registry_lock:
        _get_cached_adapter.cache_clear()


def _on_setting_changed(setting: str, **kwargs) -> None:
    if setting.startswith("AI_") or setting.startswith(("SIGLIP2_", "SMOLVLM_", "FACE_", "OCR_", "CLIP_")):
        clear_adapter_cache()


setting_changed.connect(
    _on_setting_changed,
    dispatch_uid="ai_pipeline.clear_adapter_cache_on_setting_changed",
)


def get_face_analyzer(dotted_path: str | None = None) -> BaseFaceAnalyzer:
    path = dotted_path or settings.AI_FACE_ADAPTER
    return _resolve_adapter(path, BaseFaceAnalyzer)


def get_ocr_analyzer(dotted_path: str | None = None) -> BaseOCRAnalyzer:
    path = dotted_path or settings.AI_OCR_ADAPTER
    return _resolve_adapter(path, BaseOCRAnalyzer)


def get_semantic_embedder(dotted_path: str | None = None) -> BaseSemanticEmbedder:
    path = dotted_path or settings.AI_EMBEDDER_ADAPTER
    return _resolve_adapter(path, BaseSemanticEmbedder)


def get_caption_analyzer(dotted_path: str | None = None) -> BaseCaptionAnalyzer:
    path = dotted_path or settings.AI_CAPTION_ADAPTER
    return _resolve_adapter(path, BaseCaptionAnalyzer)
