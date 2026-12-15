import logging
import os

from celery.signals import worker_process_init, worker_process_shutdown
from django.conf import settings

logger = logging.getLogger(__name__)


def warm_ai_models() -> list[str]:
    """
    Pre-load enabled pluggable AI adapters into process-level singletons
    so inference tasks never reload models from disk per task.
    """
    warmed: list[str] = []
    from apps.ai_pipeline.registry import (
        get_face_analyzer,
        get_ocr_analyzer,
        get_semantic_embedder,
    )

    if getattr(settings, "AI_ENABLE_OCR", True):
        ocr = get_ocr_analyzer()
        if hasattr(ocr, "_get_engine"):
            ocr._get_engine()
        warmed.append("ocr")

    if getattr(settings, "AI_ENABLE_FACES", True):
        face = get_face_analyzer()
        if hasattr(face, "_get_app"):
            face._get_app()
        warmed.append("face")

    if getattr(settings, "AI_ENABLE_SEMANTIC", False):
        embedder = get_semantic_embedder()
        if hasattr(embedder, "_get_vision"):
            embedder._get_vision()
        if hasattr(embedder, "_get_text"):
            embedder._get_text()
        warmed.append("semantic")

    return warmed


@worker_process_init.connect
def on_worker_process_init(**kwargs) -> None:
    """Warm AI models once when an ai_inference worker process boots."""
    if os.getenv("WORKER_ROLE") != "ai":
        return
    try:
        warmed = warm_ai_models()
        logger.info("Pre-warmed AI models on worker_process_init: %s", warmed)
    except Exception as exc:
        logger.warning("AI model pre-warming failed (will retry lazily): %s", exc)


@worker_process_shutdown.connect
def on_worker_process_shutdown(**kwargs) -> None:
    """Close persistent ExifTool subprocess cleanly on worker shutdown."""
    from apps.gallery.services.exif import close_persistent_exiftool

    close_persistent_exiftool()
