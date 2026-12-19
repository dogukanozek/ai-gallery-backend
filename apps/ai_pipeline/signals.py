import logging
import os

from celery.signals import worker_process_init, worker_process_shutdown
from django.conf import settings

logger = logging.getLogger(__name__)


def warm_ai_models(role: str | None = None) -> list[str]:
    """
    Pre-load enabled pluggable AI adapters into process-level singletons
    matching the worker's role ('faces', 'ocr', or 'ai').
    """
    target_role = role or os.getenv("WORKER_ROLE", "")
    warmed: list[str] = []
    from apps.ai_pipeline.registry import (
        get_caption_analyzer,
        get_face_analyzer,
        get_ocr_analyzer,
        get_semantic_embedder,
    )

    if target_role in ("ocr", "ai") and getattr(settings, "AI_ENABLE_OCR", True):
        ocr = get_ocr_analyzer()
        if hasattr(ocr, "_get_engine"):
            ocr._get_engine()
        warmed.append("ocr")

    if target_role in ("faces", "ai") and getattr(settings, "AI_ENABLE_FACES", True):
        face = get_face_analyzer()
        if hasattr(face, "_get_app"):
            face._get_app()
        warmed.append("face")

    if target_role in ("faces", "ai") and getattr(settings, "AI_ENABLE_SEMANTIC", False):
        embedder = get_semantic_embedder()
        if hasattr(embedder, "_get_vision"):
            embedder._get_vision()
        warmed.append("semantic")

    if target_role in ("vlm", "ai") and (
        getattr(settings, "VLM_ON_DEMAND_ENABLED", True)
        or getattr(settings, "AI_ENABLE_CAPTION", False)
    ):
        captioner = get_caption_analyzer()
        if hasattr(captioner, "_ensure_loaded"):
            captioner._ensure_loaded()
        warmed.append("vlm")

    return warmed


@worker_process_init.connect
def on_worker_process_init(**kwargs) -> None:
    """Warm AI models once when a faces/ocr/vlm/ai worker process boots."""
    role = os.getenv("WORKER_ROLE", "")
    if role not in ("faces", "ocr", "vlm", "ai"):
        return
    try:
        warmed = warm_ai_models(role=role)
        logger.info("Pre-warmed AI models (%s) on worker_process_init: %s", role, warmed)
    except Exception as exc:
        logger.warning("AI model pre-warming failed (will retry lazily): %s", exc)


@worker_process_shutdown.connect
def on_worker_process_shutdown(**kwargs) -> None:
    """Close persistent ExifTool subprocess cleanly on worker shutdown."""
    from apps.gallery.services.exif import close_persistent_exiftool

    close_persistent_exiftool()
