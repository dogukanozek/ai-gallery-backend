import logging

import redis
from celery import shared_task
from django.conf import settings

from apps.ai_pipeline.tasks import run_faces_for_photo, run_ocr_for_photo
from apps.gallery.models import Photo
from apps.gallery.services.library_scanner import (
    SCAN_LOCK_REDIS_KEY,
    scan_local_library,
)
from apps.gallery.services.media import process_photo_media

logger = logging.getLogger(__name__)


@shared_task(name="gallery.scan_local_library")
def scan_local_library_task(force: bool = False) -> dict:
    """
    Scan auto-discovered OS photo locations without copying originals.

    Uses a Redis distributed lock so periodic Beat runs and manual triggers
    never overlap.
    """
    if not force and not getattr(settings, "AUTO_SCAN_ENABLED", True):
        return {"status": "disabled"}

    try:
        client = redis.from_url(settings.CELERY_BROKER_URL, socket_connect_timeout=2)
        lock = client.lock(SCAN_LOCK_REDIS_KEY, timeout=1800, blocking_timeout=0)
        if not lock.acquire(blocking=False):
            return {"status": "already_running"}
        try:
            return scan_local_library()
        finally:
            try:
                lock.release()
            except Exception:
                pass
    except Exception:
        return scan_local_library()


@shared_task(name="gallery.process_uploaded_photo", bind=True, max_retries=2)
def process_uploaded_photo(self, photo_id: str) -> dict:
    """
    Background Celery task to extract EXIF metadata and generate 300px/1080px
    WebP thumbnails via pyvips, then dispatch isolated Face and OCR tasks in parallel.
    """
    Photo.objects.filter(id=photo_id).update(
        media_status=Photo.MediaStatus.PROCESSING,
        media_error="",
    )
    try:
        result = process_photo_media(photo_id)
    except Photo.DoesNotExist:
        logger.warning("Photo %s disappeared before media processing.", photo_id)
        return {"photo_id": photo_id, "status": "missing"}
    except Exception as exc:
        logger.exception("Media processing failed for photo %s: %s", photo_id, exc)
        Photo.objects.filter(id=photo_id).update(
            media_status=Photo.MediaStatus.FAILED,
            media_error=str(exc),
        )
        raise

    if getattr(settings, "AI_ENABLE_FACES", True) or getattr(
        settings, "AI_ENABLE_SEMANTIC", False
    ):
        run_faces_for_photo.delay(photo_id)
    if getattr(settings, "AI_ENABLE_OCR", True):
        run_ocr_for_photo.delay(photo_id)

    return result
