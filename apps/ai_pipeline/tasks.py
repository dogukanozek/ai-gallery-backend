import logging

import redis
from celery import shared_task
from django.conf import settings
from django.db import transaction

from apps.ai_pipeline.clustering import assign_unclustered_faces
from apps.ai_pipeline.services import (
    process_photo_ai,
    process_photo_faces_and_semantic,
    process_photo_ocr,
)
from apps.gallery.models import Photo

logger = logging.getLogger(__name__)


@shared_task(name="ai_pipeline.ping")
def ping_worker() -> str:
    """Simple task to verify Celery worker responsiveness."""
    return "pong"


@shared_task(name="ai_pipeline.cluster_faces")
def cluster_faces_task() -> dict[str, int]:
    """Group newly detected unclustered faces into PersonCluster records."""
    try:
        client = redis.from_url(settings.CELERY_BROKER_URL, socket_connect_timeout=2)
        lock = client.lock("ai_pipeline:cluster_faces_lock", timeout=120, blocking_timeout=0)
        if not lock.acquire(blocking=False):
            return {"total_processed": 0, "assigned_existing": 0, "created_clusters": 0, "skipped": 1}
        try:
            return assign_unclustered_faces()
        finally:
            try:
                lock.release()
            except Exception:
                pass
    except Exception:
        return assign_unclustered_faces()


def _schedule_debounced_clustering() -> None:
    """
    Queue face clustering at most once per cooldown window during bulk imports
    so individual photos do not flood the ai_faces queue with duplicate jobs.
    """
    try:
        client = redis.from_url(settings.CELERY_BROKER_URL, socket_connect_timeout=1)
        if client.set("ai_pipeline:cluster_faces_scheduled", "1", nx=True, ex=15):
            cluster_faces_task.apply_async(countdown=10)
    except Exception:
        cluster_faces_task.delay()


@shared_task(name="ai_pipeline.run_faces_for_photo", bind=True, max_retries=1)
def run_faces_for_photo(self, photo_id: str) -> dict:
    """Run fast face detection (+ optional semantic embedding) on the ai_faces queue."""
    Photo.objects.filter(id=photo_id).update(
        face_status=Photo.AIStatus.PROCESSING,
        ai_status=Photo.AIStatus.PROCESSING,
    )
    try:
        result = process_photo_faces_and_semantic(photo_id)
    except Photo.DoesNotExist:
        logger.warning("Photo %s disappeared before face analysis.", photo_id)
        return {"photo_id": photo_id, "status": "missing"}
    except Exception as exc:
        logger.exception("Face analysis failed for photo %s: %s", photo_id, exc)
        with transaction.atomic():
            Photo.objects.filter(id=photo_id).update(
                face_status=Photo.AIStatus.FAILED,
                ai_status=Photo.AIStatus.FAILED,
                ai_error=str(exc),
            )
        return {"photo_id": photo_id, "status": "failed", "error": str(exc)}

    if result.get("faces_detected", 0) > 0:
        _schedule_debounced_clustering()

    return result


@shared_task(name="ai_pipeline.run_ocr_for_photo", bind=True, max_retries=1)
def run_ocr_for_photo(self, photo_id: str) -> dict:
    """Run OCR text extraction independently on the ai_ocr queue."""
    Photo.objects.filter(id=photo_id).update(
        ocr_status=Photo.AIStatus.PROCESSING,
    )
    try:
        return process_photo_ocr(photo_id)
    except Photo.DoesNotExist:
        logger.warning("Photo %s disappeared before OCR analysis.", photo_id)
        return {"photo_id": photo_id, "status": "missing"}
    except Exception as exc:
        logger.exception("OCR analysis failed for photo %s: %s", photo_id, exc)
        Photo.objects.filter(id=photo_id).update(
            ocr_status=Photo.AIStatus.FAILED,
            ai_status=Photo.AIStatus.FAILED,
            ai_error=str(exc),
        )
        return {"photo_id": photo_id, "status": "failed", "error": str(exc)}


@shared_task(name="ai_pipeline.run_for_photo", bind=True, max_retries=1)
def run_ai_pipeline_for_photo(self, photo_id: str) -> dict:
    """
    Run all enabled pluggable AI analyzers (OCR, face detection, semantic embedding)
    for a photo in a single task.
    """
    Photo.objects.filter(id=photo_id).update(
        face_status=Photo.AIStatus.PROCESSING,
        ocr_status=Photo.AIStatus.PROCESSING,
        ai_status=Photo.AIStatus.PROCESSING,
        ai_error="",
    )
    try:
        result = process_photo_ai(photo_id)
    except Photo.DoesNotExist:
        logger.warning("Photo %s disappeared before AI pipeline execution.", photo_id)
        return {"photo_id": photo_id, "status": "missing"}
    except Exception as exc:
        logger.exception("AI pipeline failed for photo %s: %s", photo_id, exc)
        Photo.objects.filter(id=photo_id).update(
            face_status=Photo.AIStatus.FAILED,
            ocr_status=Photo.AIStatus.FAILED,
            ai_status=Photo.AIStatus.FAILED,
            ai_error=str(exc),
        )
        return {"photo_id": photo_id, "status": "failed", "error": str(exc)}

    if result.get("faces_detected", 0) > 0:
        cluster_faces_task.delay()

    return result
