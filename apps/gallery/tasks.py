import logging

from celery import shared_task

from apps.ai_pipeline.tasks import run_ai_pipeline_for_photo
from apps.gallery.models import Photo
from apps.gallery.services.media import process_photo_media

logger = logging.getLogger(__name__)


@shared_task(name="gallery.process_uploaded_photo", bind=True, max_retries=2)
def process_uploaded_photo(self, photo_id: str) -> dict:
    """
    Background Celery task to extract EXIF metadata and generate 300px/1080px
    WebP thumbnails for an uploaded photo, then trigger the AI pipeline.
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

    run_ai_pipeline_for_photo.delay(photo_id)
    return result
