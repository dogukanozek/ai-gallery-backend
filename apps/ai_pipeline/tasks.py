import logging

import redis
from celery import shared_task
from django.conf import settings

from apps.ai_pipeline.clustering import assign_unclustered_faces
from apps.ai_pipeline.services import process_photo_ai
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


@shared_task(name="ai_pipeline.run_for_photo", bind=True, max_retries=1)
def run_ai_pipeline_for_photo(self, photo_id: str) -> dict:
    """
    Run pluggable AI analyzers (OCR, face detection, semantic embedding)
    for a photo after media processing completes.
    """
    Photo.objects.filter(id=photo_id).update(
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
            ai_status=Photo.AIStatus.FAILED,
            ai_error=str(exc),
        )
        return {"photo_id": photo_id, "status": "failed", "error": str(exc)}

    if result.get("faces_detected", 0) > 0:
        cluster_faces_task.delay()

    return result
