import logging

import redis
from celery import shared_task
from django.conf import settings
from django.db import OperationalError
from django.db.models import F
from django.utils import timezone

from apps.ai_pipeline.tasks import run_faces_for_photo, run_ocr_for_photo
from apps.gallery.models import Photo
from apps.gallery.services.library_scanner import (
    SCAN_LOCK_REDIS_KEY,
    scan_local_library,
)
from apps.gallery.services.media import process_photo_media
from config.redis_client import get_redis_client

logger = logging.getLogger(__name__)


@shared_task(name="gallery.scan_local_library")
def scan_local_library_task(force: bool = False) -> dict:
    """
    Scan auto-discovered OS photo locations without copying originals.

    Uses a Redis distributed lock so periodic Beat runs and manual triggers
    never overlap. Never falls back to unlocked execution on scan errors.
    """
    if not force and not getattr(settings, "AUTO_SCAN_ENABLED", True):
        return {"status": "disabled"}

    lock = None
    try:
        client = get_redis_client()
        lock = client.lock(SCAN_LOCK_REDIS_KEY, timeout=1800, blocking_timeout=0)
        acquired = lock.acquire(blocking=False)
    except redis.RedisError as exc:
        logger.warning("Redis lock unavailable for scan_local_library: %s", exc)
        return {"status": "lock_unavailable", "error": str(exc)}

    if not acquired:
        return {"status": "already_running"}

    try:
        return scan_local_library()
    finally:
        try:
            lock.release()
        except redis.RedisError as exc:
            logger.warning("Failed releasing scan_local_library lock: %s", exc)


@shared_task(name="gallery.process_uploaded_photo", bind=True, max_retries=2)
def process_uploaded_photo(self, photo_id: str) -> dict:
    """
    Background Celery task to extract EXIF metadata and generate 300px/1080px
    WebP thumbnails via pyvips, then dispatch isolated Face and OCR tasks in parallel.
    """
    Photo.objects.filter(id=photo_id).update(
        media_status=Photo.MediaStatus.PROCESSING,
        media_error="",
        media_last_retry_at=timezone.now(),
    )
    try:
        result = process_photo_media(photo_id)
    except Photo.DoesNotExist:
        logger.warning("Photo %s disappeared before media processing.", photo_id)
        return {"photo_id": photo_id, "status": "missing"}
    except (OperationalError, TimeoutError) as exc:
        if self.request.retries < self.max_retries:
            logger.warning(
                "Transient error processing media for photo %s (retry %s/%s): %s",
                photo_id,
                self.request.retries + 1,
                self.max_retries,
                exc,
            )
            raise self.retry(exc=exc, countdown=5 * (self.request.retries + 1))
        logger.exception("Media processing failed after retries for photo %s: %s", photo_id, exc)
        Photo.objects.filter(id=photo_id).update(
            media_status=Photo.MediaStatus.FAILED,
            media_error=str(exc),
            media_retry_count=F("media_retry_count") + 1,
            media_last_retry_at=timezone.now(),
            face_status=Photo.AIStatus.FAILED,
            ocr_status=Photo.AIStatus.FAILED,
            ai_status=Photo.AIStatus.FAILED,
            ai_error=f"media: {exc}",
        )
        raise
    except Exception as exc:
        logger.exception("Media processing failed for photo %s: %s", photo_id, exc)
        Photo.objects.filter(id=photo_id).update(
            media_status=Photo.MediaStatus.FAILED,
            media_error=str(exc),
            media_retry_count=F("media_retry_count") + 1,
            media_last_retry_at=timezone.now(),
            face_status=Photo.AIStatus.FAILED,
            ocr_status=Photo.AIStatus.FAILED,
            ai_status=Photo.AIStatus.FAILED,
            ai_error=f"media: {exc}",
        )
        raise

    enable_face_group = (
        getattr(settings, "AI_ENABLE_FACES", True)
        or getattr(settings, "AI_ENABLE_SEMANTIC", True)
        or getattr(settings, "AI_ENABLE_CAPTION", False)
    )
    enable_ocr = getattr(settings, "AI_ENABLE_OCR", True)

    if enable_face_group:
        run_faces_for_photo.delay(photo_id)
    if enable_ocr:
        run_ocr_for_photo.delay(photo_id)
    if not enable_face_group and not enable_ocr:
        Photo.objects.filter(id=photo_id).update(
            face_status=Photo.AIStatus.COMPLETED,
            ocr_status=Photo.AIStatus.COMPLETED,
            ai_status=Photo.AIStatus.COMPLETED,
            ai_error="",
        )

    return result
